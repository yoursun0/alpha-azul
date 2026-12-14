import { ACTION_SPACE, OBS_SIZE, encodeObservation, type Game } from "@kiln/engine";

export interface PriorModel {
  evaluate(game: Game): Promise<{ policy: Float32Array; value: number }>;
}

/** Loads `/model.onnx` when a checkpoint has been exported. Missing file is normal. */
export async function loadPrior(): Promise<PriorModel | null> {
  try {
    const response = await fetch("/model.onnx");
    if (!response.ok) return null;
    const bytes = await response.arrayBuffer();
    const ort = await import("onnxruntime-web");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { wasm: "/ort/ort-wasm-simd-threaded.wasm" };
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    });
    const inputName = session.inputNames[0] ?? "obs";
    const policyName = session.outputNames[0] ?? "policy";
    const valueName = session.outputNames[1] ?? "value";
    return {
      async evaluate(game: Game) {
        const tensor = new ort.Tensor("float32", encodeObservation(game), [1, OBS_SIZE]);
        const output = await session.run({ [inputName]: tensor });
        const logits = output[policyName].data as Float32Array;
        const policy = softmax(logits);
        const valueData = output[valueName].data as Float32Array;
        return { policy, value: valueData[0] ?? 0 };
      },
    };
  } catch (error) {
    const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    console.error("Kiln prior failed to load", error);
    document.querySelector(".review")?.setAttribute("data-prior-error", message);
    return null;
  }
}

function softmax(logits: Float32Array): Float32Array {
  const policy = new Float32Array(ACTION_SPACE);
  let max = Number.NEGATIVE_INFINITY;
  const width = Math.min(ACTION_SPACE, logits.length);
  for (let i = 0; i < width; i += 1) max = Math.max(max, logits[i]);
  let sum = 0;
  for (let i = 0; i < width; i += 1) {
    const value = Math.exp(logits[i] - max);
    policy[i] = value;
    sum += value;
  }
  if (sum > 0) {
    for (let i = 0; i < width; i += 1) policy[i] /= sum;
  }
  return policy;
}
