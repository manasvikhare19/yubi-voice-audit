"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from src.classifiers.tier1 import Tier1Classifier
from src.generator.synthetic import SyntheticCallGenerator
from src.policy.compiler import CompiledPolicySet, PolicyCompiler

POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "rbi_fair_practices.yaml"


@pytest.fixture(scope="session")
def policy_set() -> CompiledPolicySet:
    return PolicyCompiler.from_yaml_file(POLICY_PATH)


@pytest.fixture(scope="session")
def tier1_classifier() -> Tier1Classifier:
    return Tier1Classifier.train_default(seed=101)


@pytest.fixture
def generator() -> SyntheticCallGenerator:
    return SyntheticCallGenerator(seed=999)
