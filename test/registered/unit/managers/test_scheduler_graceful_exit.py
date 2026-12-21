"""run_scheduler_process's graceful exit frees captured graphs before the communicators."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSchedulerGracefulExit(CustomTestCase):
    def _run_scheduler_process(self, events, *, loop_error=None, release_error=None):
        def release_graphs():
            if release_error is not None:
                raise release_error
            events.append("release graphs")

        scheduler = MagicMock()
        scheduler.gracefully_exit = True
        scheduler.async_d2h_worker = None
        scheduler.run_event_loop.side_effect = loop_error
        scheduler.release_all_cuda_graphs.side_effect = release_graphs
        scheduler.release_host_resources.side_effect = lambda: events.append(
            "release host resources"
        )
        with (
            patch.multiple(
                scheduler_module,
                load_plugins=MagicMock(),
                publish=MagicMock(),
                spawn_world_rank=MagicMock(),
                configure_scheduler_process=MagicMock(),
                get_observability=MagicMock(
                    return_value=SimpleNamespace(enable_trace=False)
                ),
                Scheduler=MagicMock(return_value=scheduler),
                close_custom_all_reduce=lambda: events.append(
                    "close custom all-reduce"
                ),
                abort_distributed_environment=lambda: events.append(
                    "abort distributed"
                ),
            ),
            patch.object(scheduler_module.psutil, "Process"),
            patch.object(scheduler_module.os, "killpg"),
        ):
            scheduler_module.run_scheduler_process(
                server_args=MagicMock(),
                port_args=MagicMock(),
                gpu_id=0,
                tp_rank=0,
                pp_rank=0,
                dp_rank=None,
                pipe_writer=MagicMock(),
            )

    def test_graphs_are_released_before_the_communicators(self):
        """Captured graphs outlived close_custom_all_reduce() and
        abort_distributed_environment(); a graph backend whose captured
        collectives keep communicator state could then only be torn down after
        its communicator was gone. They go first: a platform may tear
        distributed state down in release_host_resources()."""
        events = []
        self._run_scheduler_process(events)

        self.assertEqual(
            events,
            [
                "release graphs",
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )

    def test_crash_after_a_shutdown_request_skips_only_the_release(self):
        """A shutdown request can arrive and the same iteration then hit a device
        error. Releasing synchronizes the device, which may be wedged; the rest
        of the teardown runs as before."""
        events = []
        with self.assertRaises(SystemExit):
            self._run_scheduler_process(events, loop_error=RuntimeError("device"))

        self.assertEqual(
            events,
            [
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )

    def test_a_failed_release_does_not_skip_the_teardown(self):
        events = []
        with self.assertLogs(scheduler_module.logger, "ERROR") as logs:
            self._run_scheduler_process(
                events, release_error=RuntimeError("backend cleanup")
            )

        self.assertEqual(
            events,
            [
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )
        self.assertIn("Failed to release captured graphs", logs.output[0])


class TestReleaseAllCudaGraphs(CustomTestCase):
    def test_model_runner_graph_fields_default_to_none(self):
        """The base ModelRunner creates its graph runners only in
        init_cuda_graphs(), which an out-of-tree platform may override; shutdown
        still reads both fields."""
        self.assertIsNone(ModelRunner.prefill_cuda_graph_runner)
        self.assertIsNone(ModelRunner.decode_cuda_graph_runner)

    def test_target_and_spec_graphs_are_released_in_one_pass(self):
        """The target's runners and the spec worker's go through one release, so
        a runner both hold (an adaptive state's active verify graph) is freed
        once. A model runner that never captured lists None for both."""
        tp_worker = MagicMock(
            spec=TpModelWorker,
            model_runner_list=[
                SimpleNamespace(
                    prefill_cuda_graph_runner="target prefill",
                    decode_cuda_graph_runner="target decode",
                ),
                SimpleNamespace(
                    prefill_cuda_graph_runner=None, decode_cuda_graph_runner=None
                ),
            ],
        )
        tp_worker.cuda_graph_runners = MethodType(
            TpModelWorker.cuda_graph_runners, tp_worker
        )
        # The state release_all_cuda_graphs reads.
        scheduler = SimpleNamespace(
            tp_worker=tp_worker,
            draft_worker=SimpleNamespace(
                cuda_graph_runners=lambda: ["target decode", "draft decode"]
            ),
        )
        released = []

        with patch.object(
            cuda_graph_setup,
            "release_graph_runners",
            lambda runners: released.append(list(runners)) or 0,
        ):
            Scheduler.release_all_cuda_graphs(scheduler)

        self.assertEqual(
            released,
            [
                [
                    "target prefill",
                    "target decode",
                    None,
                    None,
                    "target decode",
                    "draft decode",
                ]
            ],
        )


class TestSchedulerRunOneIteration(CustomTestCase):
    def _make_scheduler(self, plans, *, early_process=False, unified_memory=False):
        events = []

        class _StreamContext:
            def __init__(self, stream):
                self._stream = stream

            def __enter__(self):
                events.append(("enter_stream", self._stream))
                return self

            def __exit__(self, exc_type, exc, tb):
                events.append(("exit_stream", self._stream))
                return False

        def make_batch(name):
            batch = SimpleNamespace(name=name)
            batch.copy = lambda: SimpleNamespace(name=f"{name}_copy")
            return batch

        resolved_plans = [
            SimpleNamespace(
                running_batch=f"running_{i}",
                batch_to_run=make_batch(b) if b is not None else None,
            )
            for i, b in enumerate(plans)
        ]
        plan_iter = iter(resolved_plans)

        scheduler = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            enable_overlap_mlx=False,
            device="cpu",
            schedule_stream=SimpleNamespace(synchronize=lambda: None),
            forward_stream=SimpleNamespace(),
            device_module=SimpleNamespace(StreamContext=_StreamContext),
            metrics_reporter=SimpleNamespace(
                start_scheduler_time_accounting=lambda: events.append(
                    "start_accounting"
                )
            ),
            gracefully_exit=False,
            pause_state=SimpleNamespace(paused=False),
            running_batch=None,
            last_batch=None,
            cur_batch_for_debug=None,
            inflight_steps=InflightSteps(),
            enable_skip_finishing_decode=False,
            enable_unified_memory=unified_memory,
            token_to_kv_pool_allocator=SimpleNamespace(
                flush_opportunistic=lambda: events.append("flush_opportunistic")
            ),
            _event_loop_prepared=False,
            _war_barrier_enabled=False,
            _sched_idled=False,
            invariant_checker=SimpleNamespace(
                run=lambda phase, batch: events.append(
                    ("invariant", batch.name if batch is not None else None)
                )
            ),
            increment_scheduler_iterations=lambda: events.append("inc_iter"),
            tick_elastic_scale=lambda: events.append("tick_elastic"),
            ingest_requests=lambda: events.append("ingest"),
            _record_scheduler_state_for_paused_engine=lambda: events.append(
                "record_paused"
            ),
            should_process_last_batch_early=lambda last_batch: (
                early_process and last_batch is not None
            ),
            get_next_batch_to_run=lambda *, running_batch, last_batch: (
                events.append(
                    ("get_next", last_batch.name if last_batch is not None else None)
                )
                or next(plan_iter)
            ),
            run_batch=lambda batch: (
                events.append(("run_batch", batch.name)) or f"result_{batch.name}"
            ),
            process_batch_result=lambda batch, result: events.append(
                ("process_result", batch.name, result)
            ),
            _apply_war_barrier=lambda: events.append("war_barrier"),
            on_idle=lambda: events.append("on_idle"),
        )
        for name in (
            "_prepare_event_loop",
            "_event_loop_normal_step",
            "_event_loop_overlap_step",
            "_pop_and_process_inflight_step",
            "run_one_iteration",
        ):
            setattr(scheduler, name, MethodType(getattr(Scheduler, name), scheduler))
        return scheduler, events

    def _patch_env(self, *, overlap: bool, pp_size: int = 1):
        return patch.multiple(
            scheduler_module,
            use_mlx=lambda: False,
            is_war_barrier_enabled=lambda: True,
            freeze_env_reads=MagicMock(),
            triton_load_watch=SimpleNamespace(
                install=MagicMock(), mark_serving_started=MagicMock()
            ),
            get_schedule=lambda: SimpleNamespace(launches_before_result=overlap),
            get_parallel=lambda: SimpleNamespace(pp_size=pp_size),
        )

    def test_normal_mode_steps_without_ipc_ingest_and_prepares_once(self):
        scheduler, events = self._make_scheduler(["b0", None, None])

        with self._patch_env(overlap=False):
            self.assertTrue(scheduler.run_one_iteration())
            self.assertTrue(scheduler._war_barrier_enabled)
            self.assertFalse(scheduler.enable_skip_finishing_decode)
            self.assertEqual(scheduler.last_batch.name, "b0")

            # Second step runs idle path and does not re-run one-time setup.
            self.assertTrue(scheduler.run_one_iteration())
            self.assertTrue(scheduler._sched_idled)
            self.assertIsNone(scheduler.last_batch)

            # Opt-in ingest_requests=True polls IPC requests.
            self.assertTrue(scheduler.run_one_iteration(ingest_requests=True))

            # gracefully_exit short-circuits and returns False.
            scheduler.gracefully_exit = True
            self.assertFalse(scheduler.run_one_iteration())

        self.assertEqual(events.count("start_accounting"), 1)
        self.assertEqual(events.count("ingest"), 1)
        self.assertIn(("run_batch", "b0"), events)
        self.assertIn(("process_result", "b0", "result_b0"), events)
        self.assertEqual(events.count("on_idle"), 2)

    def test_overlap_mode_pipelines_drains_and_supports_early_processing(self):
        scheduler, events = self._make_scheduler(["b0", "b1", None, None])

        with self._patch_env(overlap=True):
            # Step 1: launches b0, defers its result.
            self.assertTrue(scheduler.run_one_iteration())
            self.assertTrue(scheduler.enable_skip_finishing_decode)
            self.assertEqual(len(scheduler.inflight_steps), 1)
            self.assertNotIn(("process_result", "b0_copy", "result_b0"), events)

            # Step 2: launches b1, then processes b0 after launching b1.
            self.assertTrue(scheduler.run_one_iteration())
            self.assertLess(
                events.index(("run_batch", "b1")),
                events.index(("process_result", "b0_copy", "result_b0")),
            )

            # Step 3: no new batch; drains b1 without calling on_idle yet.
            self.assertTrue(scheduler.run_one_iteration())
            self.assertIn(("process_result", "b1_copy", "result_b1"), events)
            self.assertEqual(events.count("on_idle"), 0)

            # Step 4: fully idle; calls on_idle.
            self.assertTrue(scheduler.run_one_iteration())
            self.assertEqual(events.count("on_idle"), 1)

        # Early processing pops & flushes unified memory before scheduling next batch.
        early_sched, early_events = self._make_scheduler(
            ["e0", "e1"], early_process=True, unified_memory=True
        )
        with self._patch_env(overlap=True):
            self.assertTrue(early_sched.run_one_iteration())
            self.assertTrue(early_sched.run_one_iteration())
        self.assertLess(
            early_events.index(("process_result", "e0_copy", "result_e0")),
            early_events.index(("get_next", "e0")),
        )
        self.assertLess(
            early_events.index("flush_opportunistic"),
            early_events.index(("get_next", "e0")),
        )

    def test_paused_iteration_records_paused_state_and_skips_scheduling(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                scheduler, events = self._make_scheduler(["b0"])
                scheduler.pause_state.paused = True
                with self._patch_env(overlap=overlap):
                    self.assertTrue(scheduler.run_one_iteration())
                self.assertIn("record_paused", events)
                self.assertFalse(
                    any(isinstance(e, tuple) and e[0] == "get_next" for e in events)
                )

    def test_unsupported_modes_raise_not_implemented(self):
        cases = [
            ("disagg", {"disaggregation_mode": DisaggregationMode.PREFILL}, 1),
            ("pp", {}, 2),
            ("mlx_overlap", {"enable_overlap_mlx": True}, 1),
        ]
        for label, attrs, pp_size in cases:
            with self.subTest(case=label):
                scheduler, events = self._make_scheduler([])
                for k, v in attrs.items():
                    setattr(scheduler, k, v)
                with self._patch_env(overlap=False, pp_size=pp_size):
                    with self.assertRaises(NotImplementedError):
                        scheduler.run_one_iteration()
                self.assertFalse(scheduler._event_loop_prepared)
                self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
