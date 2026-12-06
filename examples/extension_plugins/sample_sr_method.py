"""Example research-only strategy. Not activated or loaded by installation."""
from cryptokolagent.extensions import PluginEvaluation, StrategyProposal


class SampleSRMethod:
    def evaluate(self, context):
        return PluginEvaluation((StrategyProposal(
            proposal_id="sample.sr.watch", hypothesis_id="sample.sr",
            state="WATCH", reason_codes=("RESEARCH_ONLY",), evidence_refs=()),))


def create_plugin():
    return SampleSRMethod()
