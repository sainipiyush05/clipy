/** Deepgram pre-recorded `/v1/listen`, with utterances for segment boundaries. */
import { z } from "zod";
import { readFile } from "node:fs/promises";
import { joinUrl, ProviderError, requestJson } from "./http.js";
import { assignUtteranceWords, groupWordsIntoSegments, toTimeline, type RelativeSegment } from "../chunking.js";
import { speakerField, uploadProgress, type AudioInput, type EngineOutput } from "./common.js";

export const DEEPGRAM_BASE_URL = "https://api.deepgram.com";
export const DEEPGRAM_DEFAULT_MODEL = "nova-3";

const SpeakerId = z.union([z.number(), z.string()]).nullish();
const Word = z
  .object({ start: z.number(), end: z.number(), word: z.string(), punctuated_word: z.string().optional(), speaker: SpeakerId })
  .passthrough();
const Utterance = z
  .object({ start: z.number(), end: z.number(), transcript: z.string(), speaker: SpeakerId, words: z.array(Word).nullish() })
  .passthrough();
const Answer = z.object({
  results: z
    .object({
      utterances: z.array(Utterance).nullish(),
      channels: z
        .array(
          z
            .object({
              detected_language: z.string().optional(),
              alternatives: z.array(z.object({ transcript: z.string().optional(), words: z.array(Word).optional() }).passthrough()).optional(),
            })
            .passthrough(),
        )
        .optional(),
    })
    .passthrough(),
});

export async function transcribeDeepgram(
  input: AudioInput,
  config: { apiKey: string; model?: string; baseUrl?: string; diarize?: boolean },
): Promise<EngineOutput> {
  const provider = "deepgram";
  const model = config.model || DEEPGRAM_DEFAULT_MODEL;
  const params = new URLSearchParams({
    model,
    smart_format: "true",
    punctuate: "true",
    utterances: "true",
    detect_language: "true",
  });
  if (config.diarize) params.set("diarize", "true");
  const url = `${joinUrl(config.baseUrl || DEEPGRAM_BASE_URL, "v1/listen")}?${params}`;
  const audio = await readFile(input.wavPath);
  const raw = await requestJson(
    provider,
    url,
    { method: "POST", headers: { Authorization: `Token ${config.apiKey}`, "Content-Type": "audio/wav" }, body: new Uint8Array(audio) },
    input.signal,
    undefined,
    { onUploadProgress: uploadProgress(input.onProgress, 0.9) },
  );
  const parsed = Answer.safeParse(raw);
  if (!parsed.success) throw new ProviderError(provider, 200, "unexpected answer shape");
  const channel = parsed.data.results.channels?.[0];
  const timedWord = (word: z.infer<typeof Word>) => ({
    start: word.start,
    end: word.end,
    text: word.punctuated_word ?? word.word,
    ...speakerField(word.speaker, config.diarize),
  });
  const words = (channel?.alternatives?.[0]?.words ?? []).map(timedWord);
  let segments: RelativeSegment[];
  const utterances = parsed.data.results.utterances;
  if (utterances && utterances.length > 0) {
    segments = utterances.map((u) => ({ start: u.start, end: u.end, text: u.transcript, ...speakerField(u.speaker, config.diarize) }));
    assignUtteranceWords(segments, words);
    for (const [index, utterance] of utterances.entries()) {
      if (utterance.words?.length) segments[index].words = utterance.words.map(timedWord);
    }
  } else {
    segments = groupWordsIntoSegments(words, " ", true);
  }
  input.onProgress?.(1);
  return {
    segments: toTimeline(segments, input.info.durationSec),
    language: channel?.detected_language,
    engine: `deepgram:${model}`,
    gaps: [],
  };
}
