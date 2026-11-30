import importlib.util

collect_ignore = [] if importlib.util.find_spec("strands_harness") else ["test_harbor_agent.py"]
