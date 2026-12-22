"""TensorFlow Environment & GPU Compatibility Test Script.

This script checks system-level TensorFlow installation status, CUDA and cuDNN build
configuration, detected GPU physical devices, compute capabilities, and performs
both an eager matrix multiplication smoke test and a Keras model training smoke
test (with and without XLA/jit_compile) on GPU:0. At the end, it prints a
structured summary report indicating what works and what does not.
"""

import os
import sys

# Suppress noisy C++ INFO/WARNING logs during the test run
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402


def run_diagnostics() -> dict:
    """Run TensorFlow environment and GPU smoke tests.

    Returns
    -------
    dict
        Dictionary containing environment metadata, detected GPUs, and test
        results (status and optional error message).
    """
    build_info = tf.sysconfig.get_build_info()
    gpus = tf.config.list_physical_devices("GPU")

    gpu_details = []
    for gpu in gpus:
        details = tf.config.experimental.get_device_details(gpu)
        gpu_details.append(
            {
                "name": gpu.name,
                "device_name": details.get("device_name", "Unknown"),
                "compute_capability": details.get("compute_capability"),
            }
        )

    results = {
        "python": sys.executable,
        "tf_version": tf.__version__,
        "built_with_cuda": tf.test.is_built_with_cuda(),
        "cuda_version": build_info.get("cuda_version", "N/A"),
        "cudnn_version": build_info.get("cudnn_version", "N/A"),
        "gpus": gpu_details,
        "tests": {},
    }

    if not gpus:
        return results

    # 1. Eager GPU matrix multiplication
    try:
        with tf.device("/GPU:0"):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            _ = tf.matmul(a, a).numpy()
        results["tests"]["Eager GPU matmul"] = (True, "")
    except Exception as e:
        results["tests"]["Eager GPU matmul"] = (False, f"{type(e).__name__}: {e}")

    # 2. Keras training smoke tests (XLA on vs. XLA off)
    for jit_compile in (True, False):
        test_name = f"Keras training (jit_compile={jit_compile})"
        try:
            with tf.device("/GPU:0"):
                inputs = tf.keras.Input(shape=(10,))
                outputs = tf.keras.layers.Dense(1)(inputs)
                model = tf.keras.Model(inputs, outputs)
                model.compile(optimizer="adam", loss="mse", jit_compile=jit_compile)
                x = tf.ones((32, 10))
                y = tf.ones((32, 1))
                model.fit(x, y, epochs=1, verbose=0)
            results["tests"][test_name] = (True, "")
        except Exception as e:
            results["tests"][test_name] = (False, f"{type(e).__name__}: {e}")

    return results


def print_report(results: dict) -> None:
    """Print a formatted diagnostic summary report."""
    line = "=" * 60
    print(f"\n{line}")
    print("TensorFlow & GPU Diagnostic Report")
    print(line)
    print(f"Python executable : {results['python']}")
    print(f"TensorFlow version: {results['tf_version']}")
    print(f"Built with CUDA   : {results['built_with_cuda']}")
    print(f"CUDA version      : {results['cuda_version']}")
    print(f"cuDNN version     : {results['cudnn_version']}")

    gpus = results["gpus"]
    print(f"Detected GPUs     : {len(gpus)}")
    for gpu in gpus:
        print(f"  - {gpu['name']} ({gpu['device_name']}), compute capability={gpu['compute_capability']}")

    print("-" * 60)
    print("Test Results:")
    if not gpus:
        print("  [SKIP] No GPU detected. Only CPU execution is available.")
        print(line)
        return

    for test_name, (passed, err) in results["tests"].items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {test_name}")
        if err:
            # Keep the error summary concise on the next line
            first_line = err.splitlines()[0]
            print(f"         Reason: {first_line}")

    print("-" * 60)
    xla_ok = results["tests"].get("Keras training (jit_compile=True)", (False, ""))[0]
    no_xla_ok = results["tests"].get("Keras training (jit_compile=False)", (False, ""))[0]

    print("Recommendation:")
    if xla_ok:
        print("  GPU is fully operational with XLA enabled (jit_compile=True).")
    elif no_xla_ok:
        print(
            "  GPU training works WITHOUT XLA. Use model.compile(..., jit_compile=False)\n"
            "  or call tf.config.optimizer.set_jit(False) before training."
        )
    else:
        print(
            "  GPU training failed under both XLA and non-XLA modes.\n"
            "  Fall back to CPU (os.environ['CUDA_VISIBLE_DEVICES'] = '-1')."
        )
    print(line)


if __name__ == "__main__":
    report_data = run_diagnostics()
    print_report(report_data)
