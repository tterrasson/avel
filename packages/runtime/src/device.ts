import { DeviceLostError } from "./errors.js";

/** Why each lost device was lost. Kept apart from plans, which `device.lost` would keep alive. */
const losses = new WeakMap<GPUDevice, GPUDeviceLostInfo>();

/** Records the loss of `device`, for {@link deviceLoss} and {@link assertDevice}. */
export function watchDevice(device: GPUDevice): void {
  void device.lost.then((info) => losses.set(device, info));
}

/** The error to report if `device` is lost. */
export function deviceLoss(device: GPUDevice): DeviceLostError | undefined {
  const info = losses.get(device);
  return info && new DeviceLostError(info);
}

/** How long to wait for the reason of a loss, once a readback was aborted. */
const LOSS_TIMEOUT_MS = 1000;

/** Maps `buffer`, a buffer nothing else unmaps, for reading. */
export async function mapRead(device: GPUDevice, buffer: GPUBuffer): Promise<void> {
  try {
    await buffer.mapAsync(GPUMapMode.READ);
  } catch (error) {
    // Only a loss aborts the mapping, and browsers may report it just after.
    if ((error as { name?: unknown } | null)?.name === "AbortError" && !losses.has(device)) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const timeout = new Promise<undefined>(
        (resolve) => (timer = setTimeout(() => resolve(undefined), LOSS_TIMEOUT_MS)),
      );
      const info = await Promise.race([device.lost, timeout]);
      clearTimeout(timer);
      if (info) losses.set(device, info);
    }
    throw deviceLoss(device) ?? error;
  }
}

/** WebGPU silently ignores the work submitted to a lost device: reject it instead. */
export function assertDevice(device: GPUDevice): void {
  if (losses.has(device)) throw deviceLoss(device);
}
