import argparse
import json
import os
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from xml.etree import ElementTree

from config import ARTIFACTS, ROOT
from core.data_generator import save_samples
from core.reporting import build_submission
from security.key_manager import SecurityError, load_keys


def test_run():
    location = ARTIFACTS / "verification"
    location.mkdir(parents=True, exist_ok=True)
    junit = location / "pytest.xml"
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}",
                                f"--basetemp={location / 'tmp'}"], cwd=ROOT, check=False)
    if completed.returncode not in (0, 1) or not junit.exists():
        raise RuntimeError(f"Test collection or execution failed with exit code {completed.returncode}.")
    root = ElementTree.parse(junit).getroot()
    suites = list(root.iter("testsuite"))
    counts = {key: sum(int(node.attrib.get(key, 0)) for node in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    cases = []
    for case in root.iter("testcase"):
        status = "Passed"
        if len(case):
            status = case[0].tag.title()
        cases.append({"name": f"{case.get('classname')}.{case.get('name')}", "status": status})
    return dict(total=counts["tests"], passed=counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
                failed=counts["failures"], errors=counts["errors"], skipped=counts["skipped"],
                security_passed=sum("test_security." in case["name"] and case["status"] == "Passed" for case in cases),
                seconds=sum(float(node.attrib.get("time", 0)) for node in suites), cases=cases)


def startup_run():
    try:
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
    except OSError:
        return {"status": "Blocked", "detail": "Loopback socket creation was unavailable."}
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
               "--server.port", str(port)]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as health:
                        if health.status == 200 and health.read().strip().lower() == b"ok":
                            with urlopen(f"http://127.0.0.1:{port}/", timeout=1) as home:
                                if home.status == 200:
                                    return {"status": "Passed", "detail": "Streamlit health and dashboard route returned HTTP 200 on loopback."}
                except (URLError, OSError):
                    time.sleep(.25)
            return {"status": "Blocked", "detail": "The Streamlit process did not respond on loopback."}
        finally:
            if server.poll() is None:
                server.terminate()


def main():
    parser = argparse.ArgumentParser(description="PredictIQ local data and release automation")
    parser.add_argument("command", choices=("samples", "release", "startup-check"))
    options = parser.parse_args()
    if options.command == "startup-check":
        result = startup_run()
        print(json.dumps(result))
        return 0 if result["status"] == "Passed" else 1
    try:
        if options.command == "samples":
            load_keys()
            cases = ("ESS",) if os.environ.get("PREDICTIQ_EPHEMERAL_KEYS") == "1" else ("HSS", "ESS")
            print(json.dumps(save_samples(cases), indent=2))
            return 0
        load_keys()
        evidence = test_run()
        startup = startup_run()
        results, sha256 = build_submission(evidence, startup)
        print(json.dumps({case: {"model": item["model_metrics"], "baseline": item["baseline_metrics"]}
                          for case, item in results.items()}, indent=2))
        print(f"PredictIQ_Submission.zip SHA256 {sha256}")
        return int(evidence["passed"] != evidence["total"] or startup["status"] != "Passed")
    except (SecurityError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
