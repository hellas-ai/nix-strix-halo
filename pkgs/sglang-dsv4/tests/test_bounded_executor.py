import concurrent.futures
import importlib.util
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import sglang


module_path = (
    Path(sglang.__file__).parent / "srt" / "model_loader" / "bounded_executor.py"
)
module_spec = importlib.util.spec_from_file_location(
    "sglang_bounded_executor_under_test", module_path
)
assert module_spec is not None and module_spec.loader is not None
bounded_executor_module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(bounded_executor_module)
BoundedThreadPoolExecutor = bounded_executor_module.BoundedThreadPoolExecutor
positive_int_from_env = bounded_executor_module.positive_int_from_env


class TestBoundedThreadPoolExecutor(unittest.TestCase):
    env_name = "SGLANG_DSV4_WEIGHT_LOAD_MAX_PENDING"

    def test_default_window_is_twice_the_worker_count(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor,
        ):
            bounded = BoundedThreadPoolExecutor(
                executor,
                max_pending=positive_int_from_env(self.env_name),
            )
        self.assertEqual(bounded.max_pending, 6)

    def test_positive_environment_override(self):
        with (
            mock.patch.dict(os.environ, {self.env_name: "2"}),
            concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor,
        ):
            bounded = BoundedThreadPoolExecutor(
                executor,
                max_pending=positive_int_from_env(self.env_name),
            )
        self.assertEqual(bounded.max_pending, 2)

    def test_invalid_environment_override_fails_clearly(self):
        for value in ("", "0", "-1", "eight"):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {self.env_name: value}
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"{self.env_name} must be a positive integer",
                ):
                    positive_int_from_env(self.env_name)

    def test_pending_futures_never_exceed_the_window(self):
        release = threading.Event()
        producer_done = threading.Event()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            bounded = BoundedThreadPoolExecutor(executor, max_pending=4)

            def produce():
                for _ in range(5):
                    bounded.submit(
                        use_async=True,
                        func=release.wait,
                    )
                producer_done.set()

            producer = threading.Thread(target=produce)
            producer.start()
            try:
                deadline = time.monotonic() + 2
                while bounded.pending_count < bounded.max_pending:
                    if time.monotonic() >= deadline:
                        self.fail("producer did not fill the pending-future window")
                    time.sleep(0.001)

                self.assertEqual(bounded.pending_count, 4)
                self.assertFalse(producer_done.is_set())
            finally:
                release.set()
                producer.join(timeout=2)

            self.assertFalse(producer.is_alive())
            self.assertTrue(producer_done.is_set())
            bounded.wait()
            self.assertEqual(bounded.pending_count, 0)

    def test_worker_exception_stops_the_next_submission(self):
        called = False

        def fail():
            raise RuntimeError("weight copy failed")

        def must_not_run():
            nonlocal called
            called = True

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            bounded = BoundedThreadPoolExecutor(executor, max_pending=1)
            bounded.submit(use_async=True, func=fail)
            with self.assertRaisesRegex(RuntimeError, "weight copy failed"):
                bounded.submit(use_async=True, func=must_not_run)

        self.assertFalse(called)

    def test_synchronous_work_remains_inline(self):
        caller_thread = threading.get_ident()
        observed_threads = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            bounded = BoundedThreadPoolExecutor(executor)
            bounded.submit(
                use_async=False,
                func=lambda: observed_threads.append(threading.get_ident()),
            )

        self.assertEqual(observed_threads, [caller_thread])
        self.assertEqual(bounded.pending_count, 0)


if __name__ == "__main__":
    unittest.main()
