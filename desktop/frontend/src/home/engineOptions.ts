import { CLOUD_TRANSCRIPTION_ENGINE, DEFAULT_TRANSCRIPTION_ENGINE, type TranscriptionEngineInfo } from "../providers/types.ts";

/**
 * 任务设置里「更多选项」给各转写引擎的那几项。取值与缺省都跟引擎（`nonoka_x.transcription.joint.Options`），
 * 只把改动过的发出去：缺省值以引擎为准，不在这里再写一份。
 */
export interface EngineOptionField {
  name: "whisper_model" | "split_length_scale" | "repair" | "song_rescue" | "aligner" | "fallback" | "overlap_cue";
  label: string;
  /** 缺省的那一项。 */
  initial: string;
  choices: Array<{ value: string; label: string; hint?: string }>;
}

export type EngineOptionValues = Partial<Record<EngineOptionField["name"], string>>;

const ON_OFF = [{ value: "on", label: "开启" }, { value: "off", label: "关闭" }];

// 人声分离始终写入 TaskRequest.separate，不放进 FIELDS 或 transcription.options。
const OPTIONAL_SEPARATION = {
  initial: false,
  choices: ON_OFF,
  hint: "人声分离默认关闭。背景音乐或音效较响时，可开启本机 BS-RoFormer 分离人声。模型缺失或分离失败时会用原音频继续转写。",
};
const DEFAULT_SEPARATION = {
  initial: true,
  choices: [
    { value: "on", label: "开启" },
    { value: "off", label: "关闭（输入已是纯人声）", hint: "仅在输入本身就是纯人声（已分离的人声轨、录音棚干声）时关闭，否则可能影响识别质量。" },
  ],
  hint: "",
};

export function separationForEngine(engine: string) {
  return engine === "whisper-large-v3" || engine === "qwen3-asr-local" ? OPTIONAL_SEPARATION : DEFAULT_SEPARATION;
}

export const WHISPER_MODEL: EngineOptionField = {
  name: "whisper_model", label: "Whisper 权重", initial: "default",
  choices: [
    { value: "default", label: "默认（Turbo）", hint: "使用 Whisper 模型层自带的权重，转写更快。" },
    { value: "large-v3", label: "Large-v3（全量高精度）", hint: "使用完整的 32 层解码器，需要更多显存和转写时间。" },
  ],
};

export const WHISPER_MODEL_HINT = "Turbo 转写更快。Large-v3 使用完整的 32 层解码器，需提前在本机安装 faster-whisper-large-v3，占用更多显存。";

type SavedOptions = Record<string, boolean | string>;

export function whisperModelValue(values: EngineOptionValues, saved?: SavedOptions): "default" | "large-v3" {
  return (values.whisper_model ?? saved?.whisperModel) === "large-v3" ? "large-v3" : "default";
}

const LENGTH: EngineOptionField = {
  name: "split_length_scale", label: "字幕长度", initial: "1",
  choices: [{ value: "0.8", label: "短一些" }, { value: "1", label: "标准" }, { value: "1.25", label: "长一些" }],
};
const REPAIR: EngineOptionField = {
  name: "repair", label: "补问漏掉的话", initial: "on",
  choices: [{ value: "on", label: "开启" }, { value: "off", label: "关闭", hint: "漏转的空档不再补问，MAI 经 Vercel 转写时也不再补回被打成星号的词" }],
};
const SONG: EngineOptionField = { name: "song_rescue", label: "补回漏掉的歌", initial: "auto", choices: [{ value: "auto", label: "开启" }, { value: "off", label: "关闭" }] };
const ALIGNER: EngineOptionField = {
  name: "aligner", label: "强制对齐", initial: "auto",
  choices: [
    { value: "auto", label: "自动" },
    { value: "on", label: "所有语言都用", hint: "对齐模型没有专门训练过的语言也用它，准确度不保证" },
    { value: "off", label: "关闭" },
  ],
};
const FALLBACK: EngineOptionField = {
  name: "fallback", label: "备用转写", initial: "",
  choices: [
    { value: "", label: "不用" },
    { value: "mai2", label: "MAI-Transcribe-2.5" },
    { value: "scribe", label: "ElevenLabs Scribe" },
    { value: "gemini-transcribe", label: "Gemini Transcribe 1" },
  ],
};
const OVERLAP: EngineOptionField = { name: "overlap_cue", label: "合并被插话切开的字幕", initial: "on", choices: ON_OFF };

const FIELDS: Record<string, EngineOptionField[]> = {
  [DEFAULT_TRANSCRIPTION_ENGINE]: [WHISPER_MODEL],
  mai2: [LENGTH, REPAIR, SONG, OVERLAP],
  scribe: [LENGTH, REPAIR, SONG, OVERLAP],
  "gemini-transcribe": [LENGTH, REPAIR, SONG, ALIGNER, OVERLAP],
  "qwen-asr": [LENGTH, REPAIR, SONG, ALIGNER, FALLBACK, OVERLAP],
  "moss-pro": [LENGTH, SONG, ALIGNER, FALLBACK, OVERLAP],
  "moss-local": [LENGTH, SONG, ALIGNER, OVERLAP],
  "qwen3-asr-local": [LENGTH, SONG, ALIGNER, OVERLAP],
  "whisper-large-v3": [LENGTH, SONG, OVERLAP],
  "moss-diarization-aligner": [LENGTH, REPAIR, SONG, OVERLAP],
};

/** 引擎转写时自己就标出说话人，不用另选「说话人分离」。Whisper 工程（本机与云端）要单独跑一步，不算。 */
export const engineLabelsSpeakers = (engine: string, info?: TranscriptionEngineInfo | null): boolean =>
  engine !== DEFAULT_TRANSCRIPTION_ENGINE && engine !== CLOUD_TRANSCRIPTION_ENGINE && (info?.features.speakers ?? true);

/** 各引擎的任务选项。云端 Whisper 使用服务端的权重。 */
export const engineOptionFields = (engine: string): EngineOptionField[] => FIELDS[engine] ?? [];

/** 批量任务保留选定的全量权重。仅在覆盖已保存的 Large-v3 时显式发送默认值。 */
export function engineOptions(engine: string, values: EngineOptionValues, saved?: SavedOptions): Record<string, unknown> {
  if (engine === DEFAULT_TRANSCRIPTION_ENGINE) {
    const model = whisperModelValue(values, saved);
    return model === "large-v3" || saved?.whisperModel === "large-v3" ? { whisper_model: model } : {};
  }
  const options: Record<string, unknown> = {};
  for (const field of engineOptionFields(engine)) {
    const value = values[field.name] ?? field.initial;
    if (value === field.initial || !field.choices.some((choice) => choice.value === value)) continue;
    options[field.name] = field.name === "split_length_scale" ? Number(value) : field.name === "overlap_cue" ? value === "on" : value;
  }
  return options;
}
