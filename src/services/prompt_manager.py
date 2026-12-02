"""YAML-based prompt management system with versioning."""

import logging
from datetime import datetime
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


class PromptTemplate:
    """A versioned prompt template loaded from YAML."""

    def __init__(self, data: dict, filepath: Path):
        """Initialize prompt template from YAML data.

        Args:
            data: Parsed YAML dict
            filepath: Path to YAML file
        """
        self.filepath = filepath
        self.version = data.get("version", "unknown")
        self.name = data.get("name", filepath.stem)
        self.description = data.get("description", "")
        self.created_at = datetime.fromisoformat(
            data.get("created_at", datetime.utcnow().isoformat())
        )

        # Prompts
        self.system_prompt = data.get("system_prompt", "")
        self.user_prompt_template = data.get("user_prompt_template", "")

        # Variables and metadata
        self.variables = data.get("variables", [])
        self.metadata = data.get("metadata", {})

        # Usage tracking
        self.total_uses = 0
        self.avg_quality_score = 0.0
        self.avg_latency_ms = 0.0

    def format(self, **variables) -> tuple[str, str]:
        """Format prompts with provided variables.

        Args:
            **variables: Variable values to substitute

        Returns:
            Tuple of (system_prompt, user_prompt)

        Raises:
            ValueError: If required variables are missing
        """
        # Check required variables
        missing = set(self.variables) - set(variables.keys())
        if missing:
            raise ValueError(f"Missing required variables for prompt '{self.name}': {missing}")

        # Format user prompt
        try:
            user_prompt = self.user_prompt_template.format(**variables)
        except KeyError as e:
            raise ValueError(f"Failed to format prompt '{self.name}': {e}") from e

        self.total_uses += 1

        return self.system_prompt, user_prompt

    def get_messages(self, **variables) -> list[dict]:
        """Get formatted messages for LLM chat API.

        Args:
            **variables: Variable values to substitute

        Returns:
            List of message dicts with 'role' and 'content'
        """
        system_prompt, user_prompt = self.format(**variables)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        return messages

    def update_metrics(
        self,
        quality_score: float | None = None,
        latency_ms: float | None = None,
    ):
        """Update rolling average metrics for this prompt.

        Args:
            quality_score: Quality score (0-100)
            latency_ms: Response latency in milliseconds
        """
        if quality_score is not None:
            # Update rolling average
            if self.total_uses > 1:
                self.avg_quality_score = (
                    self.avg_quality_score * (self.total_uses - 1) + quality_score
                ) / self.total_uses
            else:
                self.avg_quality_score = quality_score

        if latency_ms is not None:
            if self.total_uses > 1:
                self.avg_latency_ms = (
                    self.avg_latency_ms * (self.total_uses - 1) + latency_ms
                ) / self.total_uses
            else:
                self.avg_latency_ms = latency_ms

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "total_uses": self.total_uses,
            "avg_quality_score": round(self.avg_quality_score, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "variables": self.variables,
            "metadata": self.metadata,
        }


class PromptManager:
    """Manage prompt templates loaded from YAML files."""

    def __init__(self, prompts_dir: str = "prompts"):
        """Initialize prompt manager.

        Args:
            prompts_dir: Directory containing YAML prompt files
        """
        self.prompts_dir = Path(prompts_dir)
        self.prompts: dict[str, PromptTemplate] = {}
        self.load_prompts()

    def load_prompts(self):
        """Load all prompt templates from YAML files."""
        if not self.prompts_dir.exists():
            logger.warning(f"Prompts directory not found: {self.prompts_dir}")
            self.prompts_dir.mkdir(parents=True, exist_ok=True)
            return

        for yaml_file in self.prompts_dir.glob("*.yaml"):
            try:
                with open(yaml_file) as f:
                    data = yaml.safe_load(f)

                prompt = PromptTemplate(data, yaml_file)
                self.prompts[prompt.name] = prompt

                logger.info(f"Loaded prompt: {prompt.name} v{prompt.version} from {yaml_file.name}")
            except Exception as e:
                logger.error(f"Failed to load prompt from {yaml_file}: {e}")

        if not self.prompts:
            logger.warning("No prompts loaded")

    def get_prompt(self, name: str) -> PromptTemplate:
        """Get prompt template by name.

        Args:
            name: Prompt name

        Returns:
            PromptTemplate

        Raises:
            ValueError: If prompt not found
        """
        if name not in self.prompts:
            raise ValueError(f"Prompt '{name}' not found. Available: {list(self.prompts.keys())}")

        return self.prompts[name]

    def get_messages(self, name: str, **variables) -> list[dict]:
        """Get formatted messages for a prompt.

        Args:
            name: Prompt name
            **variables: Variable values

        Returns:
            List of message dicts
        """
        prompt = self.get_prompt(name)
        return prompt.get_messages(**variables)

    def update_metrics(
        self,
        name: str,
        quality_score: float | None = None,
        latency_ms: float | None = None,
    ):
        """Update metrics for a prompt.

        Args:
            name: Prompt name
            quality_score: Quality score (0-100)
            latency_ms: Response latency in milliseconds
        """
        if name in self.prompts:
            self.prompts[name].update_metrics(quality_score, latency_ms)

    def get_metrics_summary(self) -> dict:
        """Get metrics summary for all prompts.

        Returns:
            Dict mapping prompt names to metrics
        """
        return {name: prompt.to_dict() for name, prompt in self.prompts.items()}

    def reload(self):
        """Reload all prompts from disk."""
        logger.info("Reloading prompts...")
        self.prompts.clear()
        self.load_prompts()


# Global instance
prompt_manager = PromptManager()
