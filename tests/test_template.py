"""Structural tests for the CloudFormation pipeline template."""

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "ml-ops" / "infra" / "pipeline.yaml"


class CfnLoader(yaml.SafeLoader):
    pass


def _generic(loader, node):
    if isinstance(node, yaml.ScalarNode):
        return {node.tag: loader.construct_scalar(node)}
    if isinstance(node, yaml.SequenceNode):
        return {node.tag: loader.construct_sequence(node)}
    return {node.tag: loader.construct_mapping(node)}


for tag in ("!Ref", "!Sub", "!GetAtt", "!Equals", "!If", "!Join", "!Select"):
    CfnLoader.add_constructor(tag, _generic)


class TestPipelineTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = yaml.load(TEMPLATE_PATH.read_text(), Loader=CfnLoader)

    def test_template_parameters(self):
        params = self.template["Parameters"]
        self.assertIn("ConnectionArn", params)
        self.assertIn("Repo", params)
        self.assertIn("Branch", params)
        self.assertNotIn("GitHubToken", params)
        self.assertNotIn("GitHubUser", params)

    def test_pipeline_uses_codestar_connections(self):
        pipeline = self.template["Resources"]["Pipeline"]["Properties"]
        source_action = pipeline["Stages"][0]["Actions"][0]
        action_type = source_action["ActionTypeId"]
        self.assertEqual(action_type["Provider"], "CodeStarSourceConnection")
        self.assertEqual(action_type["Owner"], "AWS")
        config = source_action["Configuration"]
        self.assertIn("ConnectionArn", config)
        self.assertIn("FullRepositoryId", config)
        self.assertIn("BranchName", config)

    def test_codebuild_projects_are_modern(self):
        resources = self.template["Resources"]
        for name in ("ModelTrainingProject", "TestEndpointProjectQA"):
            env = resources[name]["Properties"]["Environment"]
            self.assertEqual(env["Image"], "aws/codebuild/standard:7.0")
            buildspec = resources[name]["Properties"]["Source"]["BuildSpec"]
            parsed = yaml.safe_load(buildspec)
            self.assertEqual(str(parsed["version"]), "0.2")
            self.assertEqual(str(parsed["runtime-versions"]["python"]), "3.11")

    def test_training_buildspec_paths_and_env_vars(self):
        project = self.template["Resources"]["ModelTrainingProject"]["Properties"]
        env_vars = {
            item["Name"] for item in project["Environment"]["EnvironmentVariables"]
        }
        self.assertEqual(
            env_vars, {"SAGEMAKER_ROLE_ARN", "DATA_BUCKET", "STACK_NAME"}
        )
        buildspec = yaml.safe_load(project["Source"]["BuildSpec"])
        commands = [
            cmd
            for phase in buildspec["phases"].values()
            for cmd in phase.get("commands", [])
        ]
        joined = "\n".join(commands)
        self.assertIn("ml-ops/source/requirements.txt", joined)
        self.assertIn("ml-ops/source/training.py", joined)
        self.assertNotIn("../source", joined)

    def test_test_buildspec(self):
        project = self.template["Resources"]["TestEndpointProjectQA"]["Properties"]
        buildspec = yaml.safe_load(project["Source"]["BuildSpec"])
        commands = [
            cmd
            for phase in buildspec["phases"].values()
            for cmd in phase.get("commands", [])
        ]
        joined = "\n".join(commands)
        self.assertIn("ml-ops/source/requirements-test.txt", joined)
        self.assertIn("ml-ops/source/test.py", joined)
        self.assertNotIn("apt-get", joined)


if __name__ == "__main__":
    unittest.main()
