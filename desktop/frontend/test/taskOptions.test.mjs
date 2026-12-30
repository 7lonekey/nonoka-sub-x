import assert from "node:assert/strict";
import test from "node:test";

import { engineLabelsSpeakers, engineOptionFields, engineOptions, separationForEngine, whisperModelValue } from "../src/home/engineOptions.ts";
import { baseEngine, engineBoostView, engineSettings, engineSettingUpdate, engineSettingValue } from "../src/components/engineChoices.ts";
import { needsJudge, newSideTrack, parseOffset, sideTrackProblem, sideTrackRequest } from "../src/home/sideTracks.ts";
import { defaultTaskRequest, rebindRequest, requestForTranscriptionEngine } from "../src/home/defaultRequest.ts";
import { LocalExecutionProvider } from "../src/providers/localProvider.ts";

const entry = { id: "loc_1", sourcePath: "/v/a.mp4", title: "a", fingerprint: "f", duration: 60 };

test("only what the user changed is sent to the engine, typed as the engine reads it", () => {
  assert.deepEqual(engineOptions("qwen-asr", {}), {});
  const values = { split_length_scale: "0.8", repair: "off", fallback: "scribe", overlap_cue: "off", aligner: "auto" };
  assert.deepEqual(engineOptions("qwen-asr", values), { split_length_scale: 0.8, repair: "off", fallback: "scribe", overlap_cue: false });
  // MAI times its own words and is never asked again elsewhere: those choices do not reach it
  assert.deepEqual(engineOptions("mai2", values), { split_length_scale: 0.8, repair: "off", overlap_cue: false });
  assert.deepEqual(engineOptions("finesub", values), {});
  assert.deepEqual(engineOptionFields("finesub-cloud"), []);
});

test("local Whisper settings and task options offer the same weights", () => {
  const [field] = engineOptionFields("finesub");
  const [setting] = engineSettings("finesub");
  assert.equal(field.name, "whisper_model");
  assert.equal(setting.name, "whisperModel");
  assert.equal(field.label, "Whisper 权重");
  assert.deepEqual(field.choices.map(({ value, label }) => [value, label]), [
    ["default", "默认（Turbo）"], ["large-v3", "Large-v3（全量高精度）"],
  ]);
  assert.deepEqual(setting.options, field.choices);
  assert.match(setting.hint, /faster-whisper-large-v3/);
  assert.equal(engineSettingValue(setting, undefined), "default");
  assert.equal(engineSettingUpdate(setting, "large-v3"), "large-v3");
  assert.equal(engineSettingValue(setting, { whisperModel: "large-v3" }), "large-v3");
  assert.equal(engineSettingUpdate(setting, "default"), null);
});

test("Whisper tasks preserve the default request and can override a saved full model with Turbo", () => {
  const saved = { whisperModel: "large-v3" };
  assert.equal(whisperModelValue({}), "default");
  assert.deepEqual(engineOptions("finesub", {}), {});
  assert.deepEqual(engineOptions("finesub", { whisper_model: "default" }), {});
  assert.deepEqual(engineOptions("finesub", { whisper_model: "unknown" }), {});
  assert.equal(whisperModelValue({}, saved), "large-v3");
  assert.deepEqual(engineOptions("finesub", {}, saved), { whisper_model: "large-v3" });
  const turbo = { whisper_model: "default" };
  assert.equal(whisperModelValue(turbo, saved), "default");
  assert.deepEqual(engineOptions("finesub", turbo, saved), turbo);
});

test("full Whisper weights reach local batches but never cloud, standalone engines or translation-only requests", () => {
  const values = { whisper_model: "large-v3" };
  const options = engineOptions("finesub", values);
  const request = defaultTaskRequest(entry);
  const local = requestForTranscriptionEngine("finesub", request, entry, false, options);
  assert.deepEqual(local.transcription, { engine: "finesub", options: values });
  assert.deepEqual(rebindRequest(local, { ...entry, id: "loc_2" }).transcription, local.transcription);
  assert.deepEqual(requestForTranscriptionEngine("finesub", request, entry, true, options).transcription.options, {});
  for (const engine of ["finesub-cloud", "whisper-large-v3", "qwen3-asr-local", "mai2"]) {
    assert.deepEqual(engineOptions(engine, values), {});
    assert.ok(!engineOptionFields(engine).some((field) => field.name === "whisper_model"));
    assert.ok(!engineSettings(engine).some((setting) => setting.name === "whisperModel"));
  }
});

const localHq = ["whisper-large-v3", "qwen3-asr-local"];

for (const engine of localHq) {
  test(`${engine} offers one optional top-level separation switch for single and batch tasks`, async () => {
    const initial = defaultTaskRequest(entry, engine);
    assert.equal(initial.separate, false);
    assert.equal(initial.transcription.engine, engine);
    assert.equal(requestForTranscriptionEngine(engine, defaultTaskRequest(entry), entry).separate, false);
    assert.ok(!engineOptionFields(engine).some((field) => field.name === "separate"));
    assert.ok(!engineSettings(engine).some((setting) => setting.name === "separate"));
    const { choices, hint } = separationForEngine(engine);
    assert.deepEqual(choices.map(({ label }) => label), ["开启", "关闭"]);
    assert.match(hint, /默认关闭.*BS-RoFormer.*原音频/);

    const options = engineOptions(engine, { separate: "on", split_length_scale: "0.8" });
    assert.deepEqual(options, { split_length_scale: 0.8 });
    const sent = [];
    const provider = new LocalExecutionProvider({
      async StartTask(request) {
        sent.push(JSON.parse(JSON.stringify(request)));
        return { schema: 1, provider: "local", task_id: "mock" };
      },
    });
    for (const separate of [false, true]) {
      const single = requestForTranscriptionEngine(engine, initial, entry, false, options, { [engine]: separate });
      await provider.start(single);
      assert.equal(sent.at(-1).separate, separate);
      assert.deepEqual(sent.at(-1).transcription, { engine, options });
      assert.equal(requestForTranscriptionEngine(engine, single, entry).separate, separate);
      const batch = rebindRequest(single, { ...entry, id: "loc_2" });
      assert.equal(batch.source.video_id, "loc_2");
      assert.equal(batch.separate, separate);
      assert.deepEqual(batch.transcription, single.transcription);
    }
  });
}

test("changing engines keeps each separation choice in its own draft", () => {
  const [whisper, qwen] = localHq;
  const choices = { [whisper]: true, finesub: false };
  const draft = defaultTaskRequest(entry);
  const choose = (engine) => requestForTranscriptionEngine(engine, draft, entry, false, {}, choices);
  assert.equal(choose(whisper).separate, true);
  assert.equal(choose(qwen).separate, false);
  assert.equal(choose("finesub").separate, false);
  assert.equal(choose("finesub-cloud").separate, true);
  assert.equal(choose(whisper).separate, true);
  assert.equal(requestForTranscriptionEngine(qwen, choose(whisper), entry).separate, false);
  assert.equal(draft.separate, true);
});

test("returning from local HQ restores the other engines' defaults and translation stays on FineSub", () => {
  const hq = defaultTaskRequest(entry, "qwen3-asr-local");
  for (const engine of ["finesub", "finesub-cloud", "mai2", "moss-local", "qwen-asr"]) {
    const request = requestForTranscriptionEngine(engine, hq, entry);
    assert.equal(request.separate, true, engine);
    assert.equal(request.transcription.engine, engine);
    assert.equal(rebindRequest(request, entry).separate, true);
  }
  assert.match(separationForEngine("finesub").choices[1].label, /纯人声/);
  const cloud = defaultTaskRequest(entry, "finesub-cloud");
  const local = requestForTranscriptionEngine("whisper-large-v3", cloud, entry);
  assert.equal(local.separate, false);
  assert.equal(local.source.kind, "local_file");
  const translation = requestForTranscriptionEngine("qwen3-asr-local", hq, entry, true);
  assert.deepEqual(translation.transcription, { engine: "finesub", options: {} });
  assert.equal(translation.separate, true);
});

test("the engine's options go into the request of that engine alone", () => {
  const request = defaultTaskRequest(entry);
  const local = requestForTranscriptionEngine("moss-pro", request, entry, false, { fallback: "mai2" });
  assert.deepEqual(local.transcription, { engine: "moss-pro", options: { fallback: "mai2" } });
  assert.deepEqual(requestForTranscriptionEngine("finesub-cloud", request, entry, false, { fallback: "mai2" }).transcription,
    { engine: "finesub-cloud", options: {} });
  assert.deepEqual(requestForTranscriptionEngine("finesub", request, entry).transcription, { engine: "finesub", options: {} });
});

test("an offset is seconds or clock time, either way round", () => {
  assert.deepEqual(["", "90", "1:30", "1:02:03.5", "-10:00", "-0"].map(parseOffset), [0, 90, 90, 3723.5, -600, 0]);
  assert.deepEqual(["abc", "1:", "1:2:3:4", "--3"].map(parseOffset), [null, null, null, null]);
});

test("a side track says what is missing, then becomes the request's", () => {
  const work = newSideTrack("media", "C:\\字幕\\第1話.ass", "auto", "k1");
  assert.match(sideTrackProblem(work), /声音/);
  assert.match(sideTrackProblem({ ...work, audio: "present" }), /来源/);
  const filled = { ...work, audio: "present", reliability: "official", offset: "2:05" };
  assert.equal(sideTrackProblem(filled), "");
  const chat = { ...newSideTrack("chat", "/x/s.live_chat.json", "ja", "k2"), offset: "-10:00" };
  assert.equal(sideTrackProblem(chat), "");
  assert.equal(needsJudge([chat]), false);
  assert.equal(needsJudge([chat, filled]), true);
  assert.equal(needsJudge([{ ...filled, audio: "absent" }]), false);
  const [first, second] = sideTrackRequest([filled, chat]);
  assert.deepEqual({ ...first, reliability: undefined }, {
    kind: "media", path: work.path, language: "ja", label: "主播同步观看的作品的字幕（第1話.ass）", offset: 125, audio: "present", reliability: undefined,
  });
  assert.match(first.reliability, /官方/);
  assert.deepEqual(second, { kind: "chat", path: chat.path, language: "ja", label: "直播间观众的实时弹幕", offset: -600 });
});

test("only the Whisper engines need speaker separation chosen; the others label speakers themselves", () => {
  for (const engine of ["finesub", "finesub-cloud"]) assert.equal(engineLabelsSpeakers(engine, { features: { speakers: true } }), false);
  for (const engine of ["mai2", "scribe", "gemini-transcribe", "qwen-asr", "moss-pro", "moss-local", "moss-diarization-aligner"]) assert.equal(engineLabelsSpeakers(engine), true);
  assert.equal(engineLabelsSpeakers("other", { features: { speakers: false } }), false);
});

test("an engine's setting shows its default until one is saved, and the default is not kept", () => {
  const [gemini] = engineSettings("gemini-transcribe");
  const [moss] = engineSettings("moss-pro");
  assert.deepEqual([engineSettingValue(gemini, undefined), engineSettingValue(moss, {})], ["off", "on"]);
  assert.equal(engineSettingValue(moss, { paid: false }), "off");
  assert.deepEqual([engineSettingUpdate(gemini, "on"), engineSettingUpdate(gemini, "off"), engineSettingUpdate(moss, "off")], [true, null, false]);
  assert.deepEqual(engineSettings("mai2"), []);
});

test("the engine boost is offered beside a cloud engine and needs local MOSS", () => {
  const boost = "moss-diarization-aligner";
  const choice = (id, kind, ready = true, issues = []) => ({ id, label: id, kind, ready, issues, billing: "", keys: [] });
  const listed = (moss) => [choice("finesub", "local-gpu"), choice("mai2", "cloud-api"), choice("moss-pro", "cloud-api"), moss,
    choice(boost, "local-gpu", false), choice("finesub-cloud", "cloud-service")];
  const ready = listed(choice("moss-local", "local-gpu"));
  const saved = { [boost]: { rows: "mai2" } };

  assert.equal(baseEngine("scribe", saved), "scribe");
  assert.equal(baseEngine(boost, saved), "mai2");
  assert.equal(baseEngine(boost, undefined), "");

  const flags = (view) => view && [view.on, view.usable, view.installable];
  assert.deepEqual(flags(engineBoostView(ready, "mai2", saved)), [false, true, false]);
  assert.deepEqual(flags(engineBoostView(ready, boost, saved)), [true, true, false]);
  assert.equal(engineBoostView(ready, "finesub", saved), null);
  assert.equal(engineBoostView(ready, "moss-local", saved), null);
  assert.equal(engineBoostView(ready.filter((item) => item.id !== boost), "mai2", saved), null);
  for (const engine of ["moss-pro", "finesub-cloud"]) assert.deepEqual(flags(engineBoostView(ready, engine, saved)), [false, false, false]);

  // MOSS not installed: nothing to turn on, but one that is on can still be turned off
  const missing = listed(choice("moss-local", "local-gpu", false, [{ code: "missing_model", message: "" }]));
  assert.deepEqual(flags(engineBoostView(missing, "mai2", saved)), [false, false, true]);
  assert.deepEqual(flags(engineBoostView(missing, boost, saved)), [true, false, true]);
  const mac = listed(choice("moss-local", "local-gpu", false, [{ code: "unsupported_platform", message: "" }]));
  assert.deepEqual(flags(engineBoostView(mac, "mai2", saved)), [false, false, false]);
});
