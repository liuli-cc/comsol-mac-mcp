"""End-to-end JSON-RPC Stdio MCP v2.0 verification against the zero-license mock backend."""

from __future__ import annotations

import asyncio
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from comsol_autonomous.batch_runner import BatchJobManager
from comsol_autonomous.manuals import ManualSearchEngine

SERVER_BIN = str(Path(__file__).resolve().parents[1] / "bin" / "comsol-mcp")

EXPECTED_TOOLS = {
    # 1. Session & discovery (5)
    "comsol_discover",
    "comsol_session_start",
    "comsol_session_attach",
    "comsol_session_status",
    "comsol_session_stop",
    # 2. Model lifecycle (7)
    "comsol_model_create",
    "comsol_model_load",
    "comsol_model_list",
    "comsol_model_save",
    "comsol_model_remove",
    "comsol_model_tree",
    "comsol_model_inspect",
    # 3. Introspection & manuals (5)
    "comsol_node_schema",
    "comsol_reference_lookup",
    "comsol_manual_list",
    "comsol_manual_index",
    "comsol_manual_search",
    # 4. Parameters & definitions (6)
    "comsol_param_set",
    "comsol_param_list",
    "comsol_selection_create",
    "comsol_variable_set",
    "comsol_function_create",
    "comsol_coupling_create",
    # 5. Geometry, materials, physics & multiphysics (9)
    "comsol_component_create",
    "comsol_geometry_add",
    "comsol_geometry_boolean",
    "comsol_geometry_build",
    "comsol_material_library",
    "comsol_material_create",
    "comsol_physics_add",
    "comsol_physics_feature_add",
    "comsol_multiphysics_add",
    # 6. Mesh (2)
    "comsol_mesh_build",
    "comsol_mesh_feature_add",
    # 7. Study, solver & diagnostics (6)
    "comsol_study_create",
    "comsol_solver_configure",
    "comsol_study_solve",
    "comsol_model_validate",
    "comsol_study_diagnose",
    "comsol_model_submit_batch",
    # 8. Postprocessing & visual QA (6)
    "comsol_dataset_create",
    "comsol_results_evaluate",
    "comsol_results_derived_value",
    "comsol_results_plot_export",
    "comsol_results_export",
    "comsol_visual_inspect",
    # 9. Scientific verification (3)
    "comsol_mesh_convergence_study",
    "comsol_parametric_sweep_batch",
    "comsol_model_diff",
    # 10. Blueprints (2)
    "comsol_blueprint_list",
    "comsol_blueprint_build",
    # 11. Universal safe API (1)
    "comsol_api_invoke",
    # 12. Async batch & gates (7)
    "comsol_batch_compile",
    "comsol_batch_start",
    "comsol_batch_status",
    "comsol_batch_log",
    "comsol_batch_cancel",
    "comsol_batch_list",
    "comsol_check_csv_gate",
}


def _parse_tool_json(result: Any) -> dict[str, Any]:
    for block in result.content:
        text = getattr(block, "text", None)
        if text is not None:
            return json.loads(text)
    raise AssertionError(f"Tool result had no text block: {result}")


class TestManualSearchFTS5(unittest.TestCase):
    def test_fts5_sanitization_and_bm25_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = ManualSearchEngine(pdf_root=Path(tmp) / "no_pdfs", db_path=Path(tmp) / "fts.sqlite3")
            pages = [
                "Introduction to finite element meshing and boundary layers.",
                "getAllowedPropertyValues(String name) returns allowed values for a property.",
                "Use model.component('comp1').cpl().create('intop1', 'Integration', 'geom1').",
            ]
            n = engine.ingest_text_document("COMSOL_Multiphysics", "PRM_Sample.pdf", pages)
            self.assertEqual(n, 3)

            res = engine.search("getAllowedPropertyValues(String name)", auto_index_core=False)
            self.assertGreaterEqual(res["hit_count"], 1)
            self.assertEqual(res["hits"][0]["page"], 2)
            self.assertEqual(res["search_mode"], "fts5_bm25")

            res2 = engine.search(".cpl().create('intop1')", auto_index_core=False)
            self.assertGreaterEqual(res2["hit_count"], 1)
            self.assertEqual(res2["hits"][0]["page"], 3)


class TestProtocolMockStdio(unittest.TestCase):
    def test_full_v2_mock_protocol_over_stdio(self) -> None:
        self.assertEqual(len(EXPECTED_TOOLS), 59)
        asyncio.run(self._run_async())

    async def _run_async(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = StdioServerParameters(
                command=SERVER_BIN,
                args=[
                    "--transport",
                    "stdio",
                    "--backend",
                    "mock",
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                    "--manuals-db",
                    str(tmp_path / "manuals.sqlite3"),
                ],
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertIsNotNone(init.server_info)

                    # Verify all 59 tools and annotations
                    tools_res = await session.list_tools()
                    tool_names = {t.name for t in tools_res.tools}
                    self.assertEqual(
                        EXPECTED_TOOLS,
                        tool_names,
                        f"Missing={sorted(EXPECTED_TOOLS - tool_names)}, Extra={sorted(tool_names - EXPECTED_TOOLS)}",
                    )
                    for t in tools_res.tools:
                        self.assertIsNotNone(t.input_schema)
                        self.assertIsNotNone(t.annotations, f"Missing annotations on {t.name}")

                    # Verify 9 resources (6 static + 3 templates)
                    res_list = await session.list_resources()
                    res_uris = {str(r.uri) for r in res_list.resources}
                    self.assertEqual(
                        res_uris,
                        {
                            "comsol://status",
                            "comsol://models",
                            "comsol://jobs",
                            "comsol://materials",
                            "comsol://blueprints",
                            "comsol://protocol/spec",
                        },
                    )
                    tmpl_list = await session.list_resource_templates()
                    tmpl_uris = {str(t.uri_template) for t in tmpl_list.resource_templates}
                    self.assertEqual(
                        tmpl_uris,
                        {
                            "comsol://model/{name}/tree",
                            "comsol://model/{name}/parameters",
                            "comsol://model/{name}/problems",
                        },
                    )

                    spec_json = json.loads((await session.read_resource("comsol://protocol/spec")).contents[0].text)
                    self.assertTrue(spec_json["ok"])
                    self.assertEqual(spec_json["data"]["protocol_version"], "2.0.0")
                    self.assertEqual(spec_json["data"]["tool_count"], 59)

                    mat_res_json = json.loads((await session.read_resource("comsol://materials")).contents[0].text)
                    self.assertTrue(mat_res_json["ok"])
                    self.assertGreaterEqual(mat_res_json["data"]["count"], 15)

                    bp_res_json = json.loads((await session.read_resource("comsol://blueprints")).contents[0].text)
                    self.assertTrue(bp_res_json["ok"])
                    self.assertEqual(bp_res_json["data"]["count"], 6)

                    # Verify 5 prompts
                    prompts_res = await session.list_prompts()
                    prompt_names = {p.name for p in prompts_res.prompts}
                    self.assertEqual(
                        prompt_names,
                        {
                            "comsol_simulate_workflow",
                            "comsol_diagnose_convergence",
                            "comsol_batch_java_workflow",
                            "comsol_autonomous_research_loop",
                            "comsol_mesh_independence_workflow",
                        },
                    )
                    p_get = await session.get_prompt("comsol_autonomous_research_loop", arguments={"research_question": "Test GCI"})
                    self.assertGreaterEqual(len(p_get.messages), 1)

                    # Blueprints, materials, manuals
                    mats = _parse_tool_json(await session.call_tool("comsol_material_library", {"query": "copper"}))
                    self.assertTrue(mats["ok"])
                    self.assertIn("copper", mats["data"]["materials"])

                    bps = _parse_tool_json(await session.call_tool("comsol_blueprint_list", {}))
                    self.assertEqual(bps["data"]["count"], 6)

                    bp = _parse_tool_json(
                        await session.call_tool("comsol_blueprint_build", {"blueprint_id": "heat_conduction_3d", "model_name": "m1"})
                    )
                    self.assertTrue(bp["ok"])
                    self.assertTrue(bp["data"]["validation"]["passed"])

                    mlist = _parse_tool_json(await session.call_tool("comsol_manual_list", {}))
                    self.assertTrue(mlist["ok"])

                    # Definitions, selections, multiphysics, boundary layer mesh, solver tune, diagnostics
                    schema = _parse_tool_json(await session.call_tool("comsol_node_schema", {"name": "m1", "node_path": "comp1/physics/ht"}))
                    self.assertTrue(schema["ok"])
                    self.assertIn("properties", schema["data"])

                    sel = _parse_tool_json(await session.call_tool("comsol_selection_create", {"name": "m1", "sel_tag": "sel_hot", "sel_type": "Box", "dim": 2}))
                    self.assertTrue(sel["ok"])

                    var = _parse_tool_json(await session.call_tool("comsol_variable_set", {"name": "m1", "variables": {"q_ana": "400*100/0.1"}}))
                    self.assertTrue(var["ok"])

                    fn = _parse_tool_json(await session.call_tool("comsol_function_create", {"name": "m1", "func_tag": "an1", "properties": {"expr": "sin(x)"}}))
                    self.assertTrue(fn["ok"])

                    cpl = _parse_tool_json(await session.call_tool("comsol_coupling_create", {"name": "m1", "op_tag": "intop1", "dim": 2}))
                    self.assertTrue(cpl["ok"])

                    mp = _parse_tool_json(await session.call_tool("comsol_multiphysics_add", {"name": "m1", "mp_tag": "te1", "coupling_type": "ThermalExpansion"}))
                    self.assertTrue(mp["ok"])

                    mf = _parse_tool_json(
                        await session.call_tool(
                            "comsol_mesh_feature_add",
                            {"name": "m1", "feature_tag": "bl1", "feature_type": "BndLayer", "bndlayer_props": {"blnlayers": 4}, "build": True},
                        )
                    )
                    self.assertTrue(mf["ok"])

                    sc = _parse_tool_json(await session.call_tool("comsol_solver_configure", {"name": "m1", "linear_solver": "mumps", "rtol": "1e-4"}))
                    self.assertTrue(sc["ok"])

                    diag = _parse_tool_json(await session.call_tool("comsol_study_diagnose", {"name": "m1"}))
                    self.assertTrue(diag["ok"])
                    self.assertTrue(diag["data"]["healthy"])

                    # Mesh convergence study with Richardson/GCI
                    gci_csv = tmp_path / "gci.csv"
                    gci = _parse_tool_json(
                        await session.call_tool(
                            "comsol_mesh_convergence_study",
                            {"name": "m1", "expression": "T", "unit": "K", "hauto_levels": [8, 7, 6], "save_csv": str(gci_csv)},
                        )
                    )
                    self.assertTrue(gci["ok"])
                    self.assertEqual(len(gci["data"]["levels"]), 3)
                    self.assertTrue(gci["data"]["gci"]["available"])
                    self.assertIn("richardson_estimate", gci["data"]["gci"])
                    self.assertIn("gci_fine_pct", gci["data"]["gci"])
                    self.assertTrue(gci_csv.exists())

                    # Dataset, derived value, visual QA (inline MCP Image blocks)
                    ds = _parse_tool_json(await session.call_tool("comsol_dataset_create", {"name": "m1", "dataset_tag": "cln1", "dataset_type": "CutLine3D"}))
                    self.assertTrue(ds["ok"])

                    dv = _parse_tool_json(await session.call_tool("comsol_results_derived_value", {"name": "m1", "num_type": "IntSurface", "expression": "ht.ntflux"}))
                    self.assertTrue(dv["ok"])
                    self.assertAlmostEqual(dv["data"]["scalar_value"], 640.0, delta=0.1)

                    vis_res = await session.call_tool(
                        "comsol_visual_inspect",
                        {"name": "m1", "output_dir": str(tmp_path / "vis"), "targets": ["mesh", "field"], "expr": "T", "views": ["iso"], "return_images": True},
                    )
                    vis_json = _parse_tool_json(vis_res)
                    self.assertTrue(vis_json["ok"])
                    self.assertEqual(vis_json["data"]["count"], 2)
                    self.assertGreaterEqual(sum(1 for b in vis_res.content if getattr(b, "type", None) == "image"), 2)

                    # Model-as-Code Java diff
                    base_java = tmp_path / "base.java"
                    await session.call_tool("comsol_model_save", {"name": "m1", "path": str(base_java), "format": "java"})
                    await session.call_tool("comsol_param_set", {"name": "m1", "params": {"T_hot": "450[K]"}})
                    diff = _parse_tool_json(await session.call_tool("comsol_model_diff", {"name": "m1", "baseline_java_path": str(base_java)}))
                    self.assertTrue(diff["ok"])
                    self.assertTrue(diff["data"]["changed"])
                    self.assertIn("450[K]", diff["data"]["unified_diff"])

                    # Security denylist still enforced
                    for forbidden in ("getClass", "getRuntime", "exec", "_secret"):
                        blocked = _parse_tool_json(await session.call_tool("comsol_api_invoke", {"name": "m1", "steps": [{"method": forbidden}]}))
                        self.assertFalse(blocked["ok"])
                        self.assertEqual(blocked["error"]["code"], "E_API_BLOCKED")

                    # CSV physical gate
                    bad_csv = tmp_path / "bad.csv"
                    with bad_csv.open("w", newline="", encoding="utf-8") as fh:
                        w = csv.writer(fh)
                        w.writerow(["time_s", "min_nz"])
                        w.writerow([0.0, 0.85])
                        w.writerow([0.1, -0.10])
                    g_bad = _parse_tool_json(
                        await session.call_tool("comsol_check_csv_gate", {"csv_path": str(bad_csv), "rules": {"columns": {"min_nz": {"min_ge": 0.20}}}})
                    )
                    self.assertTrue(g_bad["ok"])
                    self.assertFalse(g_bad["data"]["passed"])

                    stop = _parse_tool_json(await session.call_tool("comsol_session_stop", {}))
                    self.assertTrue(stop["ok"])


def _write_job_json(jobs_dir: Path, job_id: str, **overrides: Any) -> Path:
    jdir = jobs_dir / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    meta_path = jdir / "job.json"
    data: dict[str, Any] = {
        "job_id": job_id,
        "job_name": "demo_job",
        "pid": None,
        "status": "completed",
        "returncode": 0,
        "started_at": 1700000000.0,
        "ended_at": 1700000005.0,
        "wall_seconds": 5.0,
        "command": ["comsol", "batch"],
        "cwd": str(jdir),
        "input_file": str(jdir / "in.mph"),
        "output_file": str(jdir / "out.mph"),
        "log_path": str(jdir / "batch.log"),
        "stdout_path": str(jdir / "stdout.log"),
        "stderr_path": str(jdir / "stderr.log"),
        "meta_path": str(meta_path),
    }
    data.update(overrides)
    meta_path.write_text(json.dumps(data), encoding="utf-8")
    return meta_path


class TestBatchJobRecovery(unittest.TestCase):
    def test_recovered_jobs_survive_manager_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            _write_job_json(jobs_dir, "done000001", job_name="finished_case")
            _write_job_json(jobs_dir, "dead000002", job_name="killed_case", status="running", pid=999999, returncode=None, ended_at=None)
            (jobs_dir / "broken0003").mkdir()
            (jobs_dir / "broken0003" / "job.json").write_text("{not valid json", encoding="utf-8")
            (jobs_dir / "noid000004").mkdir()
            (jobs_dir / "noid000004" / "job.json").write_text("{}", encoding="utf-8")
            (jobs_dir / "zzz0000005").mkdir()
            (jobs_dir / "zzz0000005" / "job.json").write_text(json.dumps({"job_id": "bad_fields", "pid": "xyz"}), encoding="utf-8")

            mgr = BatchJobManager(comsol_bin=Path(tmp) / "no_comsol", jobs_dir=jobs_dir)
            listed = asyncio.run(mgr.list_jobs())
            self.assertEqual(listed["count"], 3)
            by_id = {j["job_id"]: j for j in listed["jobs"]}
            self.assertEqual(by_id["done000001"]["status"], "completed")
            self.assertEqual(by_id["done000001"]["job_name"], "finished_case")
            self.assertEqual(by_id["done000001"]["started_at"], 1700000000.0)
            self.assertEqual(by_id["dead000002"]["status"], "unknown")
            self.assertIsNotNone(by_id["dead000002"]["ended_at"])
            self.assertEqual(by_id["bad_fields"]["status"], "unknown")

            status = asyncio.run(mgr.get_status("done000001"))
            self.assertEqual(status["status"], "completed")
            log = asyncio.run(mgr.read_log("done000001", tail_lines=5))
            self.assertEqual(log["status"], "completed")
            cancel_done = asyncio.run(mgr.cancel_job("done000001"))
            self.assertFalse(cancel_done["cancelled"])

    def test_recovered_running_job_is_cancelled_via_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            try:
                _write_job_json(jobs_dir, "live000001", status="running", pid=proc.pid, returncode=None, ended_at=None)
                _write_job_json(jobs_dir, "gone000002", status="running", pid=999999, returncode=None, ended_at=None)

                mgr = BatchJobManager(comsol_bin=Path(tmp) / "no_comsol", jobs_dir=jobs_dir)
                listed = {j["job_id"]: j for j in asyncio.run(mgr.list_jobs())["jobs"]}
                self.assertEqual(listed["live000001"]["status"], "running")
                self.assertEqual(listed["gone000002"]["status"], "unknown")

                res = asyncio.run(mgr.cancel_job("live000001"))
                self.assertTrue(res["cancelled"])
                self.assertEqual(res["status"], "cancelled")
                self.assertIsNotNone(proc.wait(timeout=10))
                persisted = json.loads((jobs_dir / "live000001" / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted["status"], "cancelled")
                self.assertIsNotNone(persisted["ended_at"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)

    def test_started_batch_job_persists_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            fake = Path(tmp) / "fake_comsol"
            fake.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
            fake.chmod(0o755)

            async def _run() -> None:
                mgr = BatchJobManager(comsol_bin=fake, jobs_dir=jobs_dir)
                job = await mgr.start_batch(input_file=str(_write_dummy(tmp)), cores=1)
                try:
                    persisted = json.loads((jobs_dir / job["job_id"] / "job.json").read_text(encoding="utf-8"))
                    self.assertIsInstance(persisted["started_at"], float)
                    self.assertIsNone(persisted["ended_at"])
                    self.assertEqual(persisted["status"], "running")
                finally:
                    await mgr.cancel_job(job["job_id"])
                final = json.loads((jobs_dir / job["job_id"] / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(final["status"], "cancelled")
                self.assertIsInstance(final["ended_at"], float)

            asyncio.run(_run())


def _write_dummy(tmp: str) -> Path:
    p = Path(tmp) / "dummy.mph"
    p.write_text("dummy", encoding="utf-8")
    return p


if __name__ == "__main__":
    unittest.main()
