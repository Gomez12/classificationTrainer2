import Foundation
#if os(macOS)
import Metal

func probe() throws {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw NSError(domain: "MetalProbe", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "No Metal device is visible to this process."])
    }
    print("Metal device: \(device.name)")
    fflush(stdout)

    let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void square_values(device float *values [[buffer(0)]],
                                  uint index [[thread_position_in_grid]]) {
            values[index] = values[index] * values[index];
        }
        """
    let library = try device.makeLibrary(source: shader, options: nil)
    print("Metal shader compilation succeeded.")
    guard let function = library.makeFunction(name: "square_values"),
          let queue = device.makeCommandQueue(),
          let command = queue.makeCommandBuffer(),
          let encoder = command.makeComputeCommandEncoder() else {
        throw NSError(domain: "MetalProbe", code: 2,
                      userInfo: [NSLocalizedDescriptionKey: "Could not create Metal compute resources."])
    }

    let pipeline = try device.makeComputePipelineState(function: function)
    let input: [Float] = [0, 1, 2, 3]
    guard let buffer = device.makeBuffer(bytes: input,
                                         length: input.count * MemoryLayout<Float>.stride,
                                         options: .storageModeShared) else {
        throw NSError(domain: "MetalProbe", code: 3,
                      userInfo: [NSLocalizedDescriptionKey: "Could not allocate the test buffer."])
    }
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(buffer, offset: 0, index: 0)
    let threads = MTLSize(width: input.count, height: 1, depth: 1)
    encoder.dispatchThreads(threads, threadsPerThreadgroup: threads)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error {
        throw error
    }

    let values = buffer.contents().bindMemory(to: Float.self, capacity: input.count)
    let output = Array(UnsafeBufferPointer(start: values, count: input.count))
    guard output == [0, 1, 4, 9], command.status == .completed else {
        throw NSError(domain: "MetalProbe", code: 4,
                      userInfo: [NSLocalizedDescriptionKey: "Unexpected GPU output: \(output)"])
    }
    print("Metal compute succeeded: \(output)")
}

do {
    try probe()
} catch {
    fputs("Metal probe failed: \(error)\n", stderr)
    exit(1)
}
#else
fputs("This probe requires macOS.\n", stderr)
exit(1)
#endif
