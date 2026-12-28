export class AvelError extends Error {
  override name = "AvelError";
}

/**
 * The GPU device is gone, after a driver reset for example, along with every
 * model loaded on it. Create a new runtime and load them again.
 */
export class DeviceLostError extends AvelError {
  override name = "DeviceLostError";
  readonly reason: GPUDeviceLostReason;

  constructor({ reason, message }: GPUDeviceLostInfo) {
    super(`WebGPU device lost (${reason})${message ? `: ${message}` : ""}`);
    this.reason = reason;
  }
}
