"""Phase 2 structure: the shared modules exist and react_agent keeps its old names working."""
import importlib
import inspect
import unittest

from round2 import executor, ledger, projection, react_agent, validator
from round2.react_agent import ReActAgent


class RefactorStructureTest(unittest.TestCase):
    def test_new_modules_import_and_define_their_names(self):
        expected = {
            "round2.ledger": ("EvidenceLedger", "ShownObservation", "_json_safe", "_logged_args", "_dumps",
                              "_inject_row_docs", "_evidence_years", "_ungrounded_year"),
            "round2.executor": ("ToolExecutor", "POLICY_TOOL", "DATED_MODES"),
            "round2.projection": ("_scope_words", "_asks_narrower_than_rows", "_SCOPE_FIELDS", "_SCOPE_WORD",
                                  "direct_answer"),
            "round2.validator": ("_pooled_people", "_repair_answer", "_ANSWER_KEY", "_NEXT_TOP_KEY",
                                 "INVALID_SUBMIT_JSON", "MAX_VALIDATION_RETRIES", "STATUS_RANK",
                                 "validate_submission", "finalize"),
        }
        for module_name, names in expected.items():
            module = importlib.import_module(module_name)
            for name in names:
                with self.subTest(module=module_name, name=name):
                    self.assertTrue(hasattr(module, name))

    def test_tool_executor_methods(self):
        for name in ("new_ledger", "_maybe_add_catalog_note", "show", "set_policy", "_implicit_policy",
                     "install_policy", "execute", "_add_fallbacks"):
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(executor.ToolExecutor, name, None)))

    def test_react_agent_keeps_old_wrapper_names(self):
        for name in ("_execute_tool_call", "_direct_answer", "_validate_submission", "_finalize", "_show",
                     "_set_policy", "_install_policy", "_new_ledger", "_pooled_people", "_add_fallbacks",
                     "_maybe_add_catalog_note", "_implicit_policy", "answer", "_run_loop"):
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(ReActAgent, name, None)))

    def test_react_agent_reexports_moved_names(self):
        sources = {
            ledger: ("EvidenceLedger", "ShownObservation", "_json_safe", "_logged_args", "_dumps",
                     "_inject_row_docs", "_evidence_years", "_ungrounded_year"),
            executor: ("ToolExecutor", "POLICY_TOOL", "DATED_MODES"),
            projection: ("_scope_words", "_asks_narrower_than_rows", "_SCOPE_FIELDS", "_SCOPE_WORD", "direct_answer"),
            validator: ("_pooled_people", "_repair_answer", "_ANSWER_KEY", "_NEXT_TOP_KEY", "INVALID_SUBMIT_JSON",
                        "MAX_VALIDATION_RETRIES", "STATUS_RANK", "validate_submission", "finalize"),
        }
        for module, names in sources.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(react_agent, name), getattr(module, name))
        self.assertIsInstance(react_agent.SYSTEM_PROMPT, str)

    def test_run_loop_signature(self):
        params = inspect.signature(ReActAgent._run_loop).parameters
        self.assertEqual(list(params), ["self", "messages", "ledger", "first_turn", "max_turns"])
        self.assertEqual(params["messages"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        self.assertEqual(params["ledger"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        self.assertEqual(params["first_turn"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(params["first_turn"].default, 1)
        self.assertEqual(params["max_turns"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(params["max_turns"].default)

    def test_agent_attributes_are_the_executors(self):
        trace, model, structured, evidence = object(), object(), object(), object()
        agent = ReActAgent(None, trace, model, structured=structured, evidence=evidence)
        self.assertIs(agent.executor.trace, trace)
        self.assertIs(agent.model, model)
        self.assertIs(agent.structured, structured)
        self.assertIs(agent.evidence, evidence)
        self.assertIsNone(agent.catalog)
        replacement = object()
        agent.evidence = replacement
        self.assertIs(agent.executor.evidence, replacement)


if __name__ == "__main__":
    unittest.main()
