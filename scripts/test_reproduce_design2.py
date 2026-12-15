import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce


def design2_site(ec_layout=None):
    layout = ec_layout or "4+2"
    endpoint_count = sum(reproduce.EC_LAYOUTS[layout])
    servers = [
        {"address": f"10.20.0.{index + 1}", "port": 19400 + index,
         "failure_domain": 100 + index}
        for index in range(endpoint_count)
    ]
    design2 = {
        "algorithm": 1, "update_protocol": "2pc",
        "ft_replica_memory_budget_bytes": 1 << 30,
        "ft_replica_bandwidth_budget_bytes_per_sec": 2 << 30,
        "ft_replica_message_budget_per_sec": 50000,
        "ft_reclaim_dead_ratio_bp": 3000,
    }
    if ec_layout is not None:
        design2["ec_layout"] = ec_layout
    return {
        "compute": {"device": "mlx5_0", "ib_port": 1},
        "memory": {"mode": "external", "device": "mlx5_0", "ib_port": 1, "servers": servers},
        "paths": {
            "build_dir": "build", "data_dir": "data", "output_dir": "runs",
        },
        "design2": design2,
    }


class ReproduceDesign2Tests(unittest.TestCase):
    def write_site(self, site):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name) / "site.json"
        path.write_text(json.dumps(site))
        return temp, path

    def test_external_site_maps_six_servers_and_runtime_policy(self):
        temp, path = self.write_site(design2_site())
        self.addCleanup(temp.cleanup)
        (compute, memory, paths, local, remote, workers, recipes, port,
         backup, settings) = reproduce.read_site(
            path, "bfs", "smoke", design2=True)
        self.assertEqual(len(settings["servers"]), 6)
        self.assertEqual(port, 19400)
        self.assertEqual(reproduce.design2_runtime_fields(settings)["ft_method"], "ec_batch")
        self.assertFalse(recipes)
        fields = reproduce.design2_runtime_fields(settings)
        self.assertEqual(fields["server_count"], 6)
        self.assertEqual(settings["ec_layout"], "4+2")
        self.assertEqual(fields["ft_ec_data_shards"], 4)
        self.assertEqual(fields["ft_ec_parity_shards"], 2)
        self.assertEqual(fields["server_addrs"],
                         ",".join(server["address"] for server in memory["servers"]))
        self.assertEqual(fields["server_ports"], "19400,19401,19402,19403,19404,19405")
        self.assertEqual(fields["behavior_group"], 1)
        self.assertEqual(fields["enable_region_resident_placement"], 1)
        self.assertEqual(fields["region_placement_bind_groups"], 0)
        self.assertEqual(fields["local_resident_budget_bytes"], local * 4 // 5)
        self.assertEqual(fields["ft_incremental_update"], 1)
        self.assertEqual(fields["ft_incremental_one_sided"], 0)
        self.assertEqual(fields["ft_reclaim_dead_ratio_bp"], 3000)
        self.assertEqual(fields["ft_replica_failure_domains"],
                         "100,101,102,103,104,105")
        self.assertEqual(fields["ft_replica_memory_budget_bytes"], 1 << 30)
        self.assertEqual(fields["ft_replica_bandwidth_budget_bytes_per_sec"],
                         2 << 30)
        self.assertEqual(fields["ft_replica_message_budget_per_sec"], 50000)
        self.assertEqual(fields["ft_standby_endpoint"], -1)
        self.assertEqual(fields["cq_entries"], 16384)
        self.assertEqual(fields["qp_send_cap"], 128)
        self.assertEqual(fields["qp_recv_cap"], 128)
        server_fields = reproduce.design2_server_runtime_fields(
            settings, settings["servers"][2], remote)
        self.assertEqual(server_fields["server_addr"], "10.20.0.3")
        self.assertEqual(server_fields["server_count"], 6)
        self.assertEqual(server_fields["ft_incremental_update"], 1)
        self.assertEqual(server_fields["enable_region_resident_placement"], 1)
        self.assertEqual(server_fields["region_placement_bind_groups"], 0)
        self.assertEqual(server_fields["local_resident_budget_bytes"],
                         local * 4 // 5)
        self.assertEqual(server_fields["ft_incremental_one_sided"], 0)
        self.assertEqual(server_fields["cq_entries"], 16384)
        self.assertEqual(server_fields["qp_send_cap"], 128)
        self.assertEqual(server_fields["ib_device_name"], "mlx5_0")
        self.assertEqual(server_fields["ib_port"], 1)


    def test_incremental_owners_match_the_actual_background_pool(self):
        site = design2_site()
        site["compute"].update(app_cores=16, background_cores=8, mark_cores=4)
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        settings = reproduce.read_site(path, "wordcount", "full", design2=True)[9]
        for count, marks in ((8, 4), (6, 2), (2, 1)):
            with self.subTest(background=count):
                actual = settings if count == 8 else reproduce.design2_with_workers(
                    settings, count, marks)
                fields = [reproduce.design2_runtime_fields(actual)]
                fields += [reproduce.design2_server_runtime_fields(
                    actual, server, 16 * reproduce.GIB) for server in actual["servers"]]
                self.assertEqual(len(fields), 7)
                for item in fields:
                    self.assertEqual(item["evacuate_thread_cnt"], count)
                    self.assertEqual(item["mark_thread_cnt"], marks)
        self.assertEqual(settings["evacuate_thread_cnt"], 8)
        with self.assertRaises(ValueError):
            reproduce.design2_with_workers(settings, 4, 4)
        site["compute"]["background_cores"] = "8"
        path.write_text(json.dumps(site))
        with self.assertRaisesRegex(ValueError, "background_cores"):
            reproduce.read_site(path, "wordcount", "full", design2=True)

    def test_design2_layout_controls_endpoints_and_runtime_fields(self):
        expected = {"4+1": (4, 1, 5), "4+2": (4, 2, 6), "6+2": (6, 2, 8)}
        for layout, (data_shards, parity_shards, endpoints) in expected.items():
            with self.subTest(layout=layout):
                temp, path = self.write_site(design2_site(layout))
                self.addCleanup(temp.cleanup)
                result = reproduce.read_site(path, "bfs", "smoke", design2=True)
                settings = result[9]
                fields = reproduce.design2_runtime_fields(settings)
                self.assertEqual(settings["ec_layout"], layout)
                self.assertEqual(settings["server_count"], endpoints)
                self.assertEqual(len(settings["servers"]), endpoints)
                self.assertEqual(fields["server_count"], endpoints)
                self.assertEqual(fields["ft_ec_data_shards"], data_shards)
                self.assertEqual(fields["ft_ec_parity_shards"], parity_shards)
                self.assertEqual(len(fields["server_addrs"].split(",")), endpoints)
                for server in settings["servers"]:
                    server_fields = reproduce.design2_server_runtime_fields(
                        settings, server, result[4])
                    self.assertEqual(server_fields["server_count"], endpoints)
                    self.assertEqual(server_fields["ft_ec_data_shards"], data_shards)
                    self.assertEqual(server_fields["ft_ec_parity_shards"], parity_shards)

    def test_design2_layout_defaults_validates_and_requires_matching_endpoints(self):
        temp, path = self.write_site(design2_site())
        self.addCleanup(temp.cleanup)
        settings = reproduce.read_site(
            path, "bfs", "smoke", design2=True)[9]
        self.assertEqual(settings["ec_layout"], "4+2")
        self.assertEqual(settings["server_count"], 6)

        for layout, count_name in (("4+1", "five"), ("6+2", "eight")):
            with self.subTest(layout=layout):
                site = design2_site(layout)
                site["memory"]["servers"].pop()
                temp, path = self.write_site(site)
                self.addCleanup(temp.cleanup)
                with self.assertRaisesRegex(ValueError, f"exactly {count_name}"):
                    reproduce.read_site(path, "bfs", "smoke", design2=True)

        site = design2_site()
        site["design2"]["ec_layout"] = "5+1"
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        with self.assertRaisesRegex(ValueError, "ec_layout"):
            reproduce.read_site(path, "bfs", "smoke", design2=True)

    def test_design2_build_commands_pass_layout_and_preserve_legacy_flags(self):
        build = Path("build")
        legacy = reproduce.build_command_for(build, ["mg"], "mg", 12)
        self.assertEqual(
            legacy,
            ["bash", str(reproduce.ROOT / "scripts/build.sh"),
             "--build-dir", "build", "--targets", "mg",
             "--", "-DMG_UTHREAD_COUNT=12"])
        non_mg = reproduce.build_command_for(
            build, ["bfs"], "bfs", 4)
        self.assertNotIn("--", non_mg)

        site = design2_site("6+2")
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        settings = reproduce.read_site(
            path, "mg", "smoke", design2=True)[9]
        combined = reproduce.build_command_for(
            build, ["mg"], "mg", 16, settings)
        self.assertEqual(
            combined[-3:],
            ["--", "-DMG_UTHREAD_COUNT=16",
             "-DSTARFISH_EC_LAYOUT=6+2"])
        bfs = reproduce.build_command_for(
            build, ["gapbs_bfs_chunked"], "bfs", 4, settings)
        self.assertEqual(bfs[-2:], ["--", "-DSTARFISH_EC_LAYOUT=6+2"])

    def test_layout_dry_run_matches_server_ports_runtime_and_build(self):
        for layout, expected_count, data_shards, parity_shards in (
                ("4+1", 5, 4, 1), ("4+2", 6, 4, 2), ("6+2", 8, 6, 2)):
            with self.subTest(layout=layout):
                temp = tempfile.TemporaryDirectory()
                self.addCleanup(temp.cleanup)
                root = Path(temp.name)
                site = design2_site(layout)
                site["paths"] = {
                    "build_dir": str(root / "build"),
                    "data_dir": str(root / "data"),
                    "output_dir": str(root / "runs"),
                }
                path = root / "site.json"
                path.write_text(json.dumps(site))
                old_argv = sys.argv
                self.addCleanup(setattr, sys, "argv", old_argv)
                sys.argv = [
                    "reproduce.py", "--site", str(path), "--app", "bfs",
                    "--profile", "smoke", "--design2", "--dry-run",
                ]
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    reproduce.main()
                plan = json.loads(output.getvalue())
                settings = plan["design2"]
                self.assertEqual(settings["ec_layout"], layout)
                self.assertEqual(settings["server_count"], expected_count)
                self.assertEqual(len(plan["ports"]), expected_count)
                self.assertEqual(
                    settings["runtime_fields"]["ft_ec_data_shards"], data_shards)
                self.assertEqual(
                    settings["runtime_fields"]["ft_ec_parity_shards"], parity_shards)
                self.assertEqual(len(settings["server_runtime_fields"]), expected_count)
                for fields in settings["server_runtime_fields"]:
                    self.assertEqual(fields["server_count"], expected_count)
                    self.assertEqual(fields["ft_ec_data_shards"], data_shards)
                    self.assertEqual(fields["ft_ec_parity_shards"], parity_shards)
                self.assertEqual(
                    settings["build_command"][-2:],
                    ["--", f"-DSTARFISH_EC_LAYOUT={layout}"])

    def test_skip_build_help_warns_about_matching_ec_layout(self):
        old_argv = sys.argv
        self.addCleanup(setattr, sys, "argv", old_argv)
        sys.argv = ["reproduce.py", "--help"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as raised:
                reproduce.main()
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("matching design2.ec_layout", output.getvalue())

    def test_resident_budget_accepts_per_application_override(self):
        site = design2_site()
        site["profiles"] = {
            "smoke": {"bfs": {"local_resident_budget_bytes": 8 * (1 << 20)}}
        }
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        result = reproduce.read_site(path, "bfs", "smoke", design2=True)
        fields = reproduce.design2_runtime_fields(result[9])
        self.assertEqual(fields["local_resident_budget_bytes"], 8 * (1 << 20))

    def test_full_wordcount_recipes_fit_six_endpoints_without_standby(self):
        site = design2_site()
        site["profiles"] = {"full": {"wordcount": {"recipes": True}}}
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        result = reproduce.read_site(path, "wordcount", "full", design2=True)
        recipes, settings = result[6], result[9]
        self.assertTrue(recipes)
        fields = reproduce.design2_runtime_fields(settings)
        self.assertEqual(fields["server_count"], 6)
        self.assertEqual(fields["ft_method"], "ec_batch")
        self.assertEqual(fields["ft_standby_endpoint"], -1)
        self.assertEqual(fields["server_addrs"].count(","), 5)

    def test_dry_run_reports_external_policy_without_starting_servers(self):
        temp, path = self.write_site(design2_site())
        self.addCleanup(temp.cleanup)
        old_argv = sys.argv
        self.addCleanup(setattr, sys, "argv", old_argv)
        sys.argv = [
            "reproduce.py", "--site", str(path), "--app", "bfs",
            "--design2", "--dry-run", "--runtime-diagnostics",
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reproduce.main()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["memory_mode"], "external")
        self.assertIsNone(plan["memory_host"])
        self.assertEqual(plan["ports"], [19400, 19401, 19402, 19403, 19404, 19405])
        self.assertEqual(plan["design2"]["algorithm"], 1)
        self.assertEqual(plan["design2"]["update_protocol"], "2pc")
        self.assertTrue(plan["design2"]["runtime_diagnostics"])
        self.assertEqual(
            plan["design2"]["server_environment"],
            {"FARLIB_RUNTIME_DIAGNOSTICS": "1"})
        self.assertEqual(
            plan["design2"]["server_environment_unset"], ["SERVER_PORT"])
        self.assertEqual(plan["design2"]["runtime_fields"]["server_count"], 6)
        self.assertEqual(len(plan["design2"]["server_runtime_fields"]), 6)
        self.assertTrue(all(
            fields["ft_incremental_update"] == 1
            and fields["ft_incremental_one_sided"] == 0
            and fields["qp_send_cap"] == 128
            and fields["cq_entries"] == 16384
            for fields in plan["design2"]["server_runtime_fields"]))

    def test_duplicate_failure_domain_is_rejected(self):
        site = design2_site()
        site["memory"]["servers"][5]["failure_domain"] = 100
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        with self.assertRaisesRegex(ValueError, "failure_domain"):
            reproduce.read_site(path, "bfs", "smoke", design2=True)

    def test_design2_requires_external_mode_and_six_servers(self):
        site = design2_site()
        site["memory"]["servers"].pop()
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        with self.assertRaisesRegex(ValueError, "exactly six"):
            reproduce.read_site(path, "bfs", "smoke", design2=True)

    def test_legacy_managed_mode_keeps_existing_settings(self):
        site = design2_site()
        site["memory"] = {
            "ssh": "mem-host", "address": "10.21.0.1",
            "server_binary": "/opt/starfish/server", "device": "mlx5_0",
            "base_port": 19400,
        }
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        result = reproduce.read_site(path, "bfs", "smoke")
        self.assertEqual(result[7], 19400)
        self.assertIsNone(result[9])
        self.assertEqual(result[1]["ssh"], "mem-host")


    def test_nq_and_kvs_are_full_design2_only(self):
        for app in ("nq", "kva", "kvb", "kvs"):
            with self.subTest(app=app):
                with self.assertRaisesRegex(ValueError, "only with --design2"):
                    reproduce.validate_application_mode(app, "full", False)
                with self.assertRaisesRegex(ValueError, "--profile full"):
                    reproduce.validate_application_mode(app, "smoke", True)
                reproduce.validate_application_mode(app, "full", True)

    def test_new_apps_use_paper_scale_inputs_workers_and_footprints(self):
        expected = {
            "nq": (8 * reproduce.GIB, 48 * reproduce.GIB, (16, 4, 2),
                   2691 * reproduce.GIB // 100),
            "kva": (6 * reproduce.GIB, 40 * reproduce.GIB, (15, 5, 2),
                    24 * reproduce.GIB),
            "kvb": (6 * reproduce.GIB, 40 * reproduce.GIB, (15, 5, 2),
                    24 * reproduce.GIB),
            "kvs": (6 * reproduce.GIB, 40 * reproduce.GIB, (15, 5, 2),
                    24 * reproduce.GIB),
        }
        for app, values in expected.items():
            with self.subTest(app=app):
                temp, path = self.write_site(design2_site())
                self.addCleanup(temp.cleanup)
                result = reproduce.read_site(path, app, "full", design2=True)
                self.assertEqual(result[3], values[0])
                self.assertEqual(result[4], values[1])
                self.assertEqual(result[5], values[2])
                self.assertFalse(result[6])
                self.assertEqual(result[8]["workload_memory_bytes"], values[3])
                self.assertEqual(result[9]["algorithm"], 1)
        self.assertEqual(
            reproduce.paths_for_input("nq", Path("data"), "full"),
            [Path("data/full/graph")])
        for app in ("kva", "kvb", "kvs"):
            self.assertEqual(reproduce.paths_for_input(app, Path("data"), "full"), [])
        self.assertEqual(reproduce.input_fetch_app("nq"), "bfs")


    def test_new_workloads_validate_worker_geometry_and_friendster_shards(self):
        self.assertEqual(
            reproduce.design2_workload_environment("nq", 3600, 16)
            ["NHOP_UTHREAD_FACTOR"], "3")
        self.assertEqual(
            reproduce.design2_workload_environment("nq", 3600, 12)
            ["NHOP_UTHREAD_FACTOR"], "4")
        self.assertEqual(
            reproduce.design2_workload_environment("kva", 21600, 15)
            ["FARLIB_KVS_EXECUTION_MODE"], "queue")
        with self.assertRaisesRegex(ValueError, "divides 48"):
            reproduce.design2_workload_environment("nq", 3600, 15)
        with self.assertRaisesRegex(ValueError, "divisible by 3"):
            reproduce.design2_workload_environment("kvs", 21600, 16)

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        graph = Path(temp.name) / "graph"
        graph.mkdir()
        self.assertFalse(reproduce.input_is_ready("nq", graph))
        (graph / "shard-count").write_text("32\n")
        for index in range(32):
            (graph / f"edges.{index}").touch()
        self.assertTrue(reproduce.input_is_ready("nq", graph))
        (graph / "edges.31").unlink()
        self.assertFalse(reproduce.input_is_ready("nq", graph))

    def test_kvs_workload_settings_and_timeout_override(self):
        site = design2_site()
        site["profiles"] = {
            "full": {"kva": {"timeout_seconds": 1800}}
        }
        temp, path = self.write_site(site)
        self.addCleanup(temp.cleanup)
        timeout = reproduce.workload_timeout_seconds(path, "kva", "full", True)
        self.assertEqual(timeout, 1800)
        env = reproduce.design2_workload_environment("kva", timeout)
        self.assertEqual(env["FARLIB_KVS_INITIAL_DATA_COUNT"], "50331648")
        self.assertEqual(env["FARLIB_KVS_MAX_SERVE_COUNT"], "1000000000")
        self.assertEqual(env["FARLIB_KVS_MAX_RUNTIME_MS"], "1680000")
        self.assertEqual(env["FARLIB_KVS_PUT_RATIO"], "0.5")
        self.assertEqual(env["FARLIB_KVS_RANDOM_SEED"], "20260917")
        self.assertEqual(env["FARLIB_KVS_POST_VERIFY_SAMPLES"], "4096")
        self.assertEqual(env["FARLIB_KVS_VERIFY_LATEST"], "1")
        for app, ratio in (("kvb", 0.05), ("kva", 0.50), ("kvs", 0.95)):
            self.assertEqual(reproduce.KVS_PUT_RATIOS[app], ratio)
        site["profiles"]["full"]["kva"]["timeout_seconds"] = 120
        path.write_text(json.dumps(site))
        with self.assertRaisesRegex(ValueError, "timeout_seconds"):
            reproduce.workload_timeout_seconds(path, "kva", "full", True)

    def test_throughput_preset_preserves_operations_and_server_capacity(self):
        self.addCleanup(setattr, sys, "argv", sys.argv)
        for app in ("nq", "wordcount", "kvb", "kva", "kvs"):
            with self.subTest(app=app):
                site = design2_site()
                temp, path = self.write_site(site)
                self.addCleanup(temp.cleanup)
                sys.argv = ["reproduce.py", "--site", str(path), "--app", app,
                            "--profile", "full", "--design2", "--dry-run"]
                def dry_run():
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        reproduce.main()
                    return json.loads(output.getvalue())
                default = dry_run()
                self.assertNotIn("performance_preset", default)
                self.assertEqual(default["design2"]["runtime_fields"]["cq_entries"], 16384)
                sys.argv += ["--performance-preset", "throughput-v1"]
                plan = dry_run()
                profile = plan["performance_preset"]
                self.assertEqual(profile["name"], "throughput-v1")
                self.assertEqual(default["reference_workers"], plan["reference_workers"])
                self.assertEqual(default["backup"], plan["backup"])
                self.assertEqual(default["inputs"], plan["inputs"])
                self.assertEqual(plan["design2"]["runtime_fields"]["cq_entries"], 1024)
                self.assertEqual(plan["design2"]["server_runtime_fields"],
                                 default["design2"]["server_runtime_fields"])
                env = profile["environment"]
                self.assertEqual(env["FARLIB_SCOPE_COUNTER_SHARDS"], "1")
                self.assertEqual("NHOP_COMPACT_LOAD" in env, app == "nq")
                self.assertEqual(env["FARLIB_EC_BEHAVIOR_ROUTING"], "1")
                self.assertNotIn("FARLIB_EC_BENCHMARK_PHASED", env)
                if app == "wordcount":
                    self.assertEqual(env["FARLIB_WORDCOUNT_REDUCE_PREFETCH"], "8")
                    self.assertEqual(env["FARLIB_WORDCOUNT_MERGE_PREFETCH"], "8")
                    continue
                orig = default["design2_workload"]
                tuned = plan["design2_workload"]
                self.assertEqual(tuned["verification"], orig["verification"])
                self.assertEqual(tuned["environment"], {**orig["environment"], **env})
                if app == "nq":
                    self.assertEqual(tuned["environment"]["NHOP_DEGREE_LAYOUT"], "1")
                    self.assertNotIn("NHOP_COMPACT_LOAD", orig["environment"])
                    self.assertEqual(tuned["environment"]["NHOP_COMPACT_LOAD"], "1")
                    self.assertEqual(tuned["environment"]["NHOP_QUERY_COUNT"], "2000000")
                else:
                    self.assertEqual(tuned["environment"]["FARLIB_KVS_VERIFY_LATEST"], "1")
                    self.assertEqual(tuned["environment"]["FARLIB_KVS_MAX_SERVE_COUNT"],
                                     "1000000000")

    def test_throughput_preset_rejects_incompatible_modes(self):
        for name, app, profile, settings in (
                ("unknown", "nq", "full", {"local_resident_budget_bytes": 4}),
                ("throughput-v1", "wordcount", "full", None),
                ("throughput-v1", "wordcount", "smoke", {"recipes": True}),
                ("throughput-v1", "nq", "full", {"local_resident_budget_bytes": 8}),
                ("throughput-v1", "bfs", "full", {"recipes": False})):
            with self.subTest(app=app, name=name, profile=profile):
                with self.assertRaises(ValueError):
                    reproduce.performance_preset(name, app, profile, settings, 8)

    def test_new_design2_dry_runs_show_commands_inputs_and_servers(self):
        for app in ("nq", "kva", "kvb", "kvs"):
            with self.subTest(app=app):
                temp = tempfile.TemporaryDirectory()
                self.addCleanup(temp.cleanup)
                root = Path(temp.name)
                site = design2_site()
                site["paths"] = {
                    "build_dir": str(root / "build"),
                    "data_dir": str(root / "inputs"),
                    "output_dir": str(root / "runs"),
                }
                path = root / "site.json"
                path.write_text(json.dumps(site))
                old_argv = sys.argv
                self.addCleanup(setattr, sys, "argv", old_argv)
                sys.argv = [
                    "reproduce.py", "--site", str(path), "--app", app,
                    "--profile", "full", "--design2", "--dry-run",
                ]
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    reproduce.main()
                plan = json.loads(output.getvalue())
                workload = plan["design2_workload"]
                expected_target = "nhop_graph" if app == "nq" else "kvs_throughput"
                self.assertEqual(
                    workload["build_command"][
                        workload["build_command"].index("--targets") + 1],
                    expected_target)
                self.assertEqual(
                    workload["build_command"][-2:],
                    ["--", "-DSTARFISH_EC_LAYOUT=4+2"])
                self.assertEqual(workload["command"][0], workload["binary"])
                self.assertEqual(workload["external_server_start"], False)
                self.assertEqual(len(plan["design2"]["server_runtime_fields"]), 6)
                expected_pool = reproduce.SIZES["full"][app][2]
                self.assertTrue(all(
                    fields["evacuate_thread_cnt"] == expected_pool[1]
                    and fields["mark_thread_cnt"] == expected_pool[2]
                    and fields["server_count"] == 6
                    and fields["ft_incremental_update"] == 1
                    and fields["ft_incremental_one_sided"] == 0
                    for fields in plan["design2"]["server_runtime_fields"]))
                if app == "nq":
                    self.assertEqual(workload["input_fetch_command"][3], "bfs")
                    self.assertEqual(workload["verification"]["queries"], 2_000_000)
                    self.assertEqual(workload["environment"]["NHOP_UTHREAD_FACTOR"], "3")
                else:
                    self.assertIsNone(workload["input_fetch_command"])
                    self.assertEqual(workload["verification"]["object_bytes"], 512)
                    self.assertEqual(workload["verification"]["requests"], 1_000_000_000)
                    self.assertEqual(
                        workload["environment"]["FARLIB_KVS_EXECUTION_MODE"], "queue")

    def test_nq_result_requires_full_count_and_oracle_receipt(self):
        log = (
            "benchmark_lite_results: 123456789\n"
            "nq_latency_post_verify checked=4096 failures=0\n"
            "nhop_graph_result vertices=65608366 adjacency_lists=65608367 "
            "worker_count=48 random_num=7 queries=2000000 elapsed_s=1 "
            "queries_s=2000000 result=123456789\n"
        )
        reproduce.verify_result("nq", "full", log)
        self.assertIn("queries=2000000", reproduce.result_summary("nq", "full", log))
        with self.assertRaisesRegex(ValueError, "query count"):
            reproduce.verify_result(
                "nq", "full", log.replace("queries=2000000", "queries=1999999"))
        with self.assertRaisesRegex(ValueError, "post-verification"):
            reproduce.verify_result(
                "nq", "full", log.replace("failures=0", "failures=1"))

    def test_bfs_checks_all_traversals_and_releases_the_graph(self):
        log = "".join(
            f"gapbs_bfs_result iteration={i} source=1 vertices=65608367 "
            "edges=3612134270 visited=65608366 max_depth=23\n"
            for i in range(3))
        log += ("gapbs_bfs_verify status=pass closed=1 visited=65608366 "
                "max_depth=23 depth_checksum=14989852972215047 "
                "parent_errors=0 edge_depth_errors=0\nexact used bytes: 0\n")
        reproduce.verify_result("bfs", "full", log)
        for broken in (log.replace("visited=65608366", "visited=65608350", 1),
                       log.replace("edge_depth_errors=0", "edge_depth_errors=111"),
                       log.replace("depth_checksum=14989852972215047", "depth_checksum=1"),
                       log.replace("exact used bytes: 0", "exact used bytes: 4096"),
                       log.replace("iteration=1", "iteration=0")):
            with self.assertRaises(ValueError):
                reproduce.verify_result("bfs", "full", broken)

    def test_kvs_result_requires_exact_count_and_post_verification(self):
        def log_for(app):
            ratio = reproduce.KVS_PUT_RATIOS[app]
            put = int(reproduce.KVS_REQUEST_COUNT * ratio)
            get = reproduce.KVS_REQUEST_COUNT - put
            count = reproduce.KVS_REQUEST_COUNT
            return (
                "kvs.object_bytes: 512\n"
                f"kvs.put_ratio: {ratio}\n"
                "kvs.remove_ratio: 0\n"
                "kvs.zipfian: 0.99\n"
                "kvs.random_seed: 20260917\n"
                "kvs.fixed_request_count: 1\n"
                "kvs.drain_all_requests: 1 timeout_ns=30000000000\n"
                "kvs.mutating_values: 1 post_verify_default=4096\n"
                f"kvs_receipt name=warm-up generated_get={get} "
                f"generated_put={put} generated_remove=0 accepted_get={get} "
                f"accepted_put={put} accepted_remove=0 completed_get={get} "
                f"completed_put={put} completed_remove=0 "
                "accepted_equals_completed=1 request_fingerprint=123\n"
                f"kvs_rank_permutation size={reproduce.KVS_INITIAL_DATA_COUNT} seed=20260917 checksum=1\n"
                f"kvs_queue_verify mode=latest_value checked_get={get} checked_put={put} failures=0\n"
                "kvs_post_verify checked=4096 failures=0\n"
            )

        for app in ("kvb", "kva", "kvs"):
            with self.subTest(app=app):
                log = log_for(app)
                reproduce.verify_result(app, "full", log)
                self.assertIn("completed=1000000000",
                              reproduce.result_summary(app, "full", log))
                for broken in (log.replace("kvs_queue_verify ", "missing "),
                               log.replace("checked_get=", "checked_get=0"),
                               log.replace("checked_put=", "checked_put=0"),
                               log.replace("mode=latest_value", "mode=old_value"),
                               log.replace("failures=0", "failures=1", 1)):
                    with self.assertRaisesRegex(ValueError, "online validation"):
                        reproduce.verify_result(app, "full", broken)
                with self.assertRaisesRegex(ValueError, "record count"):
                    reproduce.verify_result(
                        app, "full", log.replace("size=50331648", "size=1024"))
                with self.assertRaisesRegex(ValueError, "exactly 1e9"):
                    reproduce.verify_result(
                        app, "full", log.replace(
                            "completed_remove=0", "completed_remove=1"))
                with self.assertRaisesRegex(ValueError, "post-verification"):
                    reproduce.verify_result(
                        app, "full", log.replace(
                            "kvs_post_verify checked=4096 failures=0",
                            "kvs_post_verify checked=4096 failures=1"))


if __name__ == "__main__":
    unittest.main()
