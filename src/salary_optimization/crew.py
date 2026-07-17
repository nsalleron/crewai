"""CrewAI crew definition for workforce salary optimization.

This mirrors the workshop notebook (10_CrewAI_1.2.1_Cost_Review) but follows
the official CrewAI project layout: agents and tasks are declared in
``config/*.yaml`` and wired together here with the ``@CrewBase`` decorators.
"""

import os

from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task


@CrewBase
class SalaryOptimizationCrew:
    """Crew that analyzes a workforce and proposes salary cost reductions."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def _llm(self) -> LLM:
        """Shared LLM configuration.

        The model is read from the ``MODEL`` environment variable so it can be
        swapped (e.g. to a cheaper model for the workshop) without touching code.
        Defaults to ``gpt-4-turbo`` to match the original notebook.
        """
        return LLM(model=os.getenv("MODEL", "gpt-4-turbo"))

    # ----- Agents ---------------------------------------------------------

    @agent
    def data_analyst(self) -> Agent:
        return Agent(config=self.agents_config["data_analyst"], llm=self._llm())

    @agent
    def cost_optimizer(self) -> Agent:
        return Agent(config=self.agents_config["cost_optimizer"], llm=self._llm())

    @agent
    def geo_specialist(self) -> Agent:
        return Agent(config=self.agents_config["geo_specialist"], llm=self._llm())

    @agent
    def role_specialist(self) -> Agent:
        return Agent(config=self.agents_config["role_specialist"], llm=self._llm())

    # ----- Tasks ----------------------------------------------------------

    @task
    def analysis_task(self) -> Task:
        return Task(config=self.tasks_config["analysis_task"])

    @task
    def cost_reduction_task(self) -> Task:
        return Task(config=self.tasks_config["cost_reduction_task"])

    @task
    def geo_balance_task(self) -> Task:
        return Task(config=self.tasks_config["geo_balance_task"])

    @task
    def role_balance_task(self) -> Task:
        return Task(config=self.tasks_config["role_balance_task"])

    # ----- Crew -----------------------------------------------------------

    @crew
    def crew(self) -> Crew:
        """Create the workforce optimization crew (sequential, with memory)."""
        return Crew(
            agents=self.agents,  # collected by the @agent decorators
            tasks=self.tasks,  # collected by the @task decorators
            process=Process.sequential,
            verbose=True,
            memory=True,  # enable agent memory for context retention
        )
