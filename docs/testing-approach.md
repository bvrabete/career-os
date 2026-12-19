# Testing Strategy for LangChain and LangGraph Applications

**Technical Design Document**

**Version:** 1.0  
**Date:** December 2026

---

## 1. Executive Summary

Agentic applications built with LangChain and LangGraph introduce testing challenges that differ from conventional software applications.

Although Pydantic provides strong structural validation of data exchanged between agents, it does not guarantee that:

- Agents produce semantically correct information.
- Downstream agents receive the intended data.
- Workflow orchestration behaves correctly.
- Changes to prompts, models, or schemas do not introduce regressions.
- Error handling and recovery mechanisms work reliably.

This document proposes a layered testing strategy that separates structural correctness, agent behaviour, workflow orchestration, semantic quality, and regression testing.

The central principle is to treat every agent-to-agent interaction as an API contract and to test the application at multiple levels of abstraction.

The recommended technology stack is:

- **pytest:** Primary testing framework.
- **Pydantic v2:** Data contracts and validation.
- **LangChain / LangGraph:** Agent execution and orchestration.
- **LangSmith:** Execution tracing, datasets, and LLM evaluations.
- **Hypothesis:** Property-based testing of data contracts.

The approach prioritises deterministic tests for CI/CD while retaining dedicated evaluation pipelines for actual LLM behaviour.

## 2. Architectural Principles

### 2.1 Contract-first agent architecture

Every agent should have an explicitly defined input and output contract.

For example:

```python
from pydantic import BaseModel, Field
from typing import Literal

class ResearchResult(BaseModel):
    topic: str
    findings: list[str]
    confidence: float = Field(ge=0, le=1)

class AnalysisResult(BaseModel):
    summary: str
    sentiment: Literal[
        "positive",
        "negative",
        "neutral"
    ]
    recommendations: list[str]
```

An agent should consume a known Pydantic model and produce another known Pydantic model.

Conceptually:

```text
ResearchAgent:
    Input: ResearchRequest
    Output: ResearchResult

AnalysisAgent:
    Input: ResearchResult
    Output: AnalysisResult

RecommendationAgent:
    Input: AnalysisResult
    Output: RecommendationResult
```

This creates explicit boundaries between agents and allows each component to be developed and tested independently.

### 2.2 Separation of concerns

The implementation should distinguish between:

1. Agent business logic.
2. LLM interaction.
3. Data validation.
4. Workflow orchestration.
5. External tools and integrations.

LLM dependencies should be injected rather than embedded directly into business logic.

This enables deterministic testing using fake or mocked LLM implementations.

### 2.3 Structural versus semantic correctness

Two independent quality dimensions must be evaluated.

**Structural correctness**

Does the output conform to the declared Pydantic contract?

Examples:
- Mandatory fields exist.
- Field types are correct.
- Enum values are valid.
- Numeric constraints are respected.
- Unexpected fields are rejected where appropriate.

**Semantic correctness**

Does the output make sense in the context of the task?

Examples:
- Sentiment reflects the supplied evidence.
- Recommendations follow from the analysis.
- Important information has not been omitted.
- Conclusions are supported by the input.
- Contradictions are identified appropriately.

Pydantic addresses the first dimension, not the second.

These dimensions must have separate testing and reporting mechanisms.

---

## 3. Testing Layers

The proposed architecture consists of five testing layers.

### 3.1 Layer 1 – Contract testing

**Objective:** Verify that all Pydantic models enforce their declared contracts.

Contract tests should be independent of LangChain, LangGraph, and LLM providers.

For every model, test:

- Valid construction.
- Missing mandatory fields.
- Incorrect field types.
- Invalid enum values.
- Numeric constraints.
- Nested model validation.
- Unexpected fields.
- Serialization and deserialization.
- Schema compatibility.

Example:

```python
import pytest
from pydantic import ValidationError

def test_valid_research_result():
    result = ResearchResult(
        topic="Artificial Intelligence",
        findings=["Adoption is increasing"],
        confidence=0.95
    )

    assert result.confidence == 0.95

def test_invalid_confidence():
    with pytest.raises(ValidationError):
        ResearchResult(
            topic="AI",
            findings=[],
            confidence=1.5
        )

def test_serialization_roundtrip():
    original = ResearchResult(
        topic="AI",
        findings=["Finding 1"],
        confidence=0.9
    )

    restored = ResearchResult.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original
```

For important contracts, use strict validation and explicitly configure handling of unexpected fields.

For example:

```python
from pydantic import BaseModel, ConfigDict

class AgentResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid"
    )
```

This prevents unexpected fields from being silently accepted.

**Schema evolution**

Pydantic can generate JSON Schema:

```python
schema = ResearchResult.model_json_schema()
```

These schemas can be version-controlled and used to detect breaking changes.

Examples of potentially breaking changes:

- Renaming a field.
- Changing an optional field into a mandatory field.
- Changing a field type.
- Restricting previously accepted enum values.
- Changing nested model definitions.

Contract testing should detect these changes before they affect downstream agents.

### 3.2 Layer 2 – Agent unit testing

**Objective:** Test individual agents independently of actual LLM execution.

The recommended approach is dependency injection.

Example agent:

```python
class AnalysisAgent:

    def __init__(self, llm):
        self.llm = llm

    def execute(
        self,
        research: ResearchResult
    ) -> AnalysisResult:

        result = self.llm.invoke(
            research.model_dump_json()
        )

        return AnalysisResult.model_validate(result)
```

A deterministic fake implementation can replace the actual LLM:

```python
class FakeAnalysisLLM:

    def invoke(self, prompt):
        return {
            "summary": "The findings are positive.",
            "sentiment": "positive",
            "recommendations": [
                "Continue research"
            ]
        }
```

The test:

```python
def test_analysis_agent():

    agent = AnalysisAgent(FakeAnalysisLLM())

    research = ResearchResult(
        topic="AI",
        findings=["Adoption is increasing"],
        confidence=0.95
    )

    result = agent.execute(research)

    assert isinstance(result, AnalysisResult)
    assert result.sentiment == "positive"
    assert len(result.recommendations) == 1
```

Tests should cover:

- Correct input model.
- Correct output model.
- Business rules.
- Validation failures.
- Exception handling.
- Retry behaviour.
- Fallback behaviour.
- Unexpected LLM responses.

The fake implementation should return controlled responses rather than attempting to simulate LLM intelligence.

The objective is to test application behaviour, not model quality.

### 3.3 Layer 3 – Workflow integration testing

**Objective:** Verify that agents interact correctly through the actual orchestration implementation.

This layer tests the integration between agents while replacing actual LLM calls with deterministic fakes.

Consider the following workflow:

```text
Research Agent
      |
      | ResearchResult
      v
Analysis Agent
      |
      | AnalysisResult
      v
Recommendation Agent
      |
      | RecommendationResult
      v
Final Result
```

The integration test should verify:

- Correct execution order.
- Correct input/output handoffs.
- State updates.
- Conditional routing.
- Error propagation.
- Retry and recovery mechanisms.
- Final workflow result.

Importantly, verify what each downstream agent actually receives.

Example:

```python
class FakeAnalysisAgent:

    def __init__(self):
        self.received_input = None

    def execute(self, research):
        self.received_input = research

        return AnalysisResult(
            summary="Positive findings",
            sentiment="positive",
            recommendations=["Continue"]
        )
```

The test can assert:

```python
assert (
    fake_analysis_agent.received_input
    == expected_research_result
)
```

This is more valuable than merely checking the final output because it verifies the actual contract between components.

**LangGraph-specific considerations**

For LangGraph implementations, integration tests should additionally cover:

- Node execution.
- State transitions.
- State reducers.
- Conditional edges.
- Checkpoint creation.
- Resume and recovery.
- Interrupt handling.
- Parallel node execution.
- Tool execution and failures.

Where possible, create fresh graph instances and isolated checkpointers for individual tests.

### 3.4 Layer 4 – Semantic evaluation testing

**Objective:** Measure whether agents produce meaningful and correct results.

This layer requires actual LLM execution.

Structural validation alone cannot establish that an agent has correctly interpreted its input.

A valid Pydantic object may still contain incorrect conclusions.

For example, an agent could return a positive sentiment classification despite receiving overwhelmingly negative findings.

The recommended approach is to create a golden evaluation dataset.

Example:

| Scenario | Input | Expected result |
|---|---|---|
| Positive findings | Positive evidence | Positive sentiment |
| Negative findings | Negative evidence | Negative sentiment |
| Conflicting findings | Mixed evidence | Neutral or qualified result |
| Insufficient evidence | Limited information | Low confidence |
| Empty findings | No evidence | Explicit failure or fallback |

Each evaluation should measure:

1. Successful Pydantic validation.
2. Correct classification.
3. Information retention.
4. Factual consistency.
5. Unsupported conclusions.
6. Recommendation relevance.
7. Appropriate handling of insufficient evidence.

Use deterministic assertions whenever possible.

For complex semantic evaluation, use an LLM-as-judge approach with explicit evaluation criteria.

The judge should receive:
- Original input.
- Expected behaviour or reference answer.
- Actual agent output.
- Evaluation criteria.

Evaluation results should be recorded independently of ordinary unit-test results.

LLM outputs are nondeterministic, so semantic evaluations should use appropriate thresholds and tolerances rather than requiring exact textual equality.

### 3.5 Layer 5 – Regression testing

**Objective:** Detect unintended changes in agent behaviour when application components evolve.

Relevant changes include:

- System prompts.
- User prompts.
- Pydantic schemas.
- LLM providers.
- Model versions.
- Generation parameters.
- Tool definitions.
- Agent orchestration.
- Business logic.

Persist representative historical executions.

A useful execution record:

```python
from pydantic import BaseModel

class AgentExecutionRecord(BaseModel):
    agent_name: str
    input: dict
    output: dict | None
    validation_errors: list[str] = []
    model_name: str
    prompt_version: str
```

Historical executions can then be replayed against newer implementations.

Compare:

- Contract validation success.
- Output schema compatibility.
- Critical field values.
- Required information retention.
- Semantic evaluation scores.
- Error and retry behaviour.

Avoid relying on exact output equality for nondeterministic LLM responses.

Instead, compare meaningful properties of the output.

---

## 4. Recommended Test Architecture

Organise the test suite by testing responsibility.

```text
tests/
|
+-- contracts/
|   +-- test_research_result.py
|   +-- test_analysis_result.py
|   +-- test_recommendation_result.py
|
+-- agents/
|   +-- test_research_agent.py
|   +-- test_analysis_agent.py
|   +-- test_recommendation_agent.py
|
+-- workflows/
|   +-- test_research_workflow.py
|   +-- test_full_workflow.py
|
+-- evaluations/
|   +-- test_research_quality.py
|   +-- test_analysis_quality.py
|
+-- regression/
|   +-- fixtures/
|   +-- test_historical_executions.py
|
+-- integration/
    +-- test_llm_provider.py
    +-- test_end_to_end.py
```

The directory structure should reflect the application's actual architecture.

For larger applications, consider maintaining separate test fixtures and evaluation datasets per agent.

## 5. Recommended Technology Stack

| Technology | Responsibility |
|---|---|
| pytest | Main testing framework |
| Pydantic v2 | Data validation and contracts |
| Hypothesis | Property-based testing |
| LangChain | Agent and Runnable abstractions |
| LangGraph | Workflow orchestration |
| LangSmith | Tracing, datasets and evaluations |

### pytest

Use as the central testing framework.

Recommended features:
- Fixtures.
- Parameterised tests.
- Mocking.
- Test markers.
- Coverage reporting.

### Pydantic

Use as the source of truth for agent input/output contracts.

Avoid duplicating the same validation rules in multiple places.

### Hypothesis

Use property-based testing to generate many possible inputs and verify that models consistently enforce their constraints.

This is particularly useful for nested models, optional fields, numerical boundaries, and collections.

### LangSmith

Use for:
- Capturing execution traces.
- Persisting datasets.
- Running evaluation experiments.
- Comparing prompt versions.
- Monitoring execution quality.
- Investigating failures.

LangSmith complements pytest; it does not replace deterministic application testing.

---

## 6. CI/CD Integration

The testing architecture should support different execution profiles.

Not every test needs to run against an actual LLM.

| Test category | LLM dependency | Execution frequency |
|---|---|---|
| Pydantic contracts | None | Every commit |
| Agent unit tests | Mock | Every commit |
| Workflow integration | Mock | Every commit |
| Semantic evaluations | Real | Nightly / selected PRs |
| Full integration | Real | Pre-release |
| Historical regression | Mock and real | On relevant changes |

### Suggested pipeline

```text
Developer Commit
       |
       v
Contract Tests
       |
       v
Agent Unit Tests
       |
       v
Workflow Integration Tests
       |
       v
Code Coverage
       |
       v
Build / Package
       |
       v
Semantic Evaluation
       |
       v
Regression Evaluation
       |
       v
Release Approval
```

The deterministic tests should be mandatory for every commit.

Real LLM evaluations can run on a scheduled basis or against selected changes, depending on API costs and execution time.

For production releases, establish minimum quality thresholds for semantic evaluations.

---

## 7. Additional Design Recommendations

### 7.1 Validate every agent boundary

Even if an upstream agent returns a Pydantic model, validate again when the data crosses a serialization, persistence, or process boundary.

For example:

```python
validated_input = ResearchResult.model_validate(
    upstream_output
)
```

This is especially important when agents communicate through databases, queues, APIs, or persisted LangGraph state.

### 7.2 Version agent contracts

Consider maintaining explicit schema versions for important agent interfaces.

A schema change should trigger tests against every known downstream consumer.

This is particularly important when agents are deployed independently or when persisted workflow states need to remain compatible with newer application versions.

### 7.3 Test failure scenarios

Include deliberately invalid responses:

- Missing mandatory fields.
- Incorrect types.
- Invalid enum values.
- Malformed JSON.
- Unexpected fields.
- Contradictory information.
- Excessively large responses.
- LLM timeouts.
- Tool failures.

Verify that the system either recovers appropriately or fails explicitly.

### 7.4 Maintain execution observability

Every production agent execution should ideally capture:

- Agent identifier.
- Input contract version.
- Output contract version.
- Model identifier.
- Prompt version.
- Execution duration.
- Validation status.
- Retry count.
- Failure information.

This creates a direct connection between testing, regression analysis, and production observability.

---

## 8. Quality Metrics

The following metrics provide a useful starting point.

| Metric | Measurement |
|---|---|
| Contract coverage | Percentage of contracts with validation tests |
| Boundary coverage | Percentage of handoffs tested |
| Node coverage | Percentage of agent nodes tested |
| Routing coverage | Percentage of workflow paths tested |
| Schema validation rate | Percentage of valid outputs |
| Semantic accuracy | Percentage of satisfactory evaluations |
| Regression rate | Percentage of evaluations that regress |
| Recovery success | Percentage of recoverable failures handled successfully |

Recommended initial objectives:

- 100% of agent contracts covered by tests.
- 100% of critical agent handoffs covered by integration tests.
- All conditional workflow branches covered.
- All critical failure and recovery paths tested.
- Semantic quality measured using representative datasets.
- No unapproved breaking contract changes.

Code coverage alone should not be treated as evidence of agent quality.

---

## 9. Implementation Roadmap

A phased implementation reduces complexity and provides value early.

### Phase 1 – Establish contracts

- Identify all agents.
- Define Pydantic input/output models.
- Document agent dependencies.
- Introduce contract validation tests.
- Generate and version JSON Schemas.

**Deliverable:** A documented and tested contract layer.

### Phase 2 – Introduce deterministic agent testing

- Refactor LLM dependencies for injection.
- Implement fake LLMs.
- Create individual agent unit tests.
- Cover validation and failure scenarios.

**Deliverable:** Deterministic unit testing for all agents.

### Phase 3 – Workflow integration

- Test real orchestration with fake agents.
- Verify handoffs and state transitions.
- Test conditional routing.
- Test checkpointing and recovery where applicable.

**Deliverable:** Repeatable workflow integration tests.

### Phase 4 – Semantic evaluation

- Build representative evaluation datasets.
- Execute tests against real LLMs.
- Define semantic evaluation criteria.
- Introduce evaluation thresholds.
- Integrate LangSmith where appropriate.

**Deliverable:** Measurable agent quality.

### Phase 5 – Regression and CI/CD

- Persist historical execution records.
- Introduce replay tests.
- Track schema and prompt versions.
- Integrate deterministic tests into every commit.
- Introduce scheduled semantic evaluations.

**Deliverable:** Continuous quality assurance across agent and workflow changes.

---

## 10. Final Recommendations

The recommended strategy is based on five complementary testing layers:

1. **Contract testing:** Ensure Pydantic models enforce structural correctness.
2. **Agent unit testing:** Verify individual agent behaviour using deterministic LLM mocks.
3. **Workflow integration testing:** Verify data handoffs, state transitions, and orchestration.
4. **Semantic evaluation:** Measure the actual quality and correctness of LLM-generated information.
5. **Regression testing:** Detect behavioural changes caused by prompts, models, schemas, and code modifications.

The most important architectural decision is to separate LLM execution from application logic.

This makes it possible to test the majority of the application deterministically, without incurring LLM API costs or dealing with nondeterministic outputs during ordinary CI/CD execution.

Actual LLM execution should be concentrated in dedicated semantic evaluation and integration pipelines.

**The ultimate objective is to make the agentic application as testable and maintainable as a conventional software system, without pretending that structural validation alone guarantees intelligent or correct behaviour.**