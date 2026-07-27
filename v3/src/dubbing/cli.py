"""Click CLI entry point for the dubbing tool.

Provides the `main` command that parses arguments, loads configuration,
initializes providers, runs the pipeline, and reports costs.

Requirements: 15.1, 15.2, 15.3, 15.4, 15.5, 15.6, 15.7, 15.8, 15.9, 15.10, 15.11, 15.12
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click

from dubbing.config import ConfigurationError, FullPipelineConfig, load_config
from dubbing.pipeline import DubbingPipeline, PipelineError, PipelineOptions
from dubbing.provider_factory import ProviderError, create_providers


def _load_pipeline_config(config_path: Path | None) -> FullPipelineConfig:
    """Load pipeline configuration from the given path or default config.yaml in CWD.

    Args:
        config_path: Explicit config file path, or None to use default.

    Returns:
        Validated FullPipelineConfig.

    Raises:
        click.ClickException: If config cannot be loaded.
    """
    if config_path is not None:
        path = Path(config_path)
    else:
        path = Path.cwd() / "config.yaml"
        if not path.exists():
            raise click.ClickException(
                f"Configuration file not found: {path}\n"
                "Provide a config file with --config or create config.yaml in the working directory."
            )

    try:
        return load_config(path)
    except ConfigurationError as e:
        raise click.ClickException(
            f"Configuration error ({e.module}/{e.key}): {e.message}"
        ) from e


def _init_providers(config: FullPipelineConfig) -> tuple:
    """Initialize provider instances based on configuration.

    Uses the provider factory to load implementations based on the
    provider names specified in configuration.

    Returns:
        Tuple of (transcriber, translator, synthesizer, separator).

    Raises:
        click.ClickException: If provider initialization fails.
    """
    try:
        return create_providers(config)
    except ProviderError as e:
        raise click.ClickException(
            f"Provider initialization failed: {e}"
        ) from e
    except Exception as e:
        raise click.ClickException(
            f"Provider initialization failed: {e}"
        ) from e


@click.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Output directory (default: same directory as input file).",
)
@click.option(
    "--voz",
    type=click.Choice(["masculina", "feminina"], case_sensitive=False),
    default="masculina",
    help="Voice gender for synthesis (default: masculina).",
)
@click.option(
    "--apenas-legendas",
    is_flag=True,
    default=False,
    help="Generate only subtitles, skip voice synthesis and video assembly.",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable debug output with detailed intermediate data.",
)
@click.option(
    "--manter-temp",
    is_flag=True,
    default=False,
    help="Preserve temporary files after processing.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True),
    default=None,
    help="Path to custom configuration file.",
)
def main(
    input_file: str,
    output: str | None,
    voz: str,
    apenas_legendas: bool,
    debug: bool,
    manter_temp: bool,
    config_path: str | None,
) -> None:
    """Dub a technical video from English to Brazilian Portuguese.

    INPUT_FILE is the path to the video file to be dubbed.
    Supported formats: MP4, MKV, AVI, MOV, WebM.
    """
    # Resolve input path
    input_path = Path(input_file).resolve()

    # Determine output directory
    if output is not None:
        output_dir = Path(output).resolve()
    else:
        output_dir = input_path.parent

    # Create output directory if it doesn't exist (Req 15.12)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Configure logging
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # Load configuration
    cfg_path = Path(config_path) if config_path else None
    config = _load_pipeline_config(cfg_path)

    # Initialize providers
    transcriber, translator, synthesizer, separator = _init_providers(config)

    # Build pipeline options
    options = PipelineOptions(
        voice=voz,
        subtitles_only=apenas_legendas,
        debug=debug,
        keep_temp=manter_temp,
    )

    # Create pipeline
    pipeline = DubbingPipeline(
        config=config,
        options=options,
        transcriber=transcriber,
        translator=translator,
        synthesizer=synthesizer,
        separator=separator,
    )

    # Run the pipeline
    try:
        result = asyncio.run(pipeline.run(input_path, output_dir))
    except PipelineError as e:
        click.echo(
            f"Error [{e.step}]: {e.message}", err=True
        )
        if e.remediation:
            click.echo(f"  Suggestion: {e.remediation}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)

    # Display cost report
    cost_estimator = pipeline.cost_estimator
    cost_estimator.report_actual(result.cost_report)

    # Display output path
    click.echo(f"\nOutput: {result.output_path}")

    # Display warnings
    if result.warnings:
        click.echo("\nWarnings:")
        for warning in result.warnings:
            click.echo(click.style(f"  ⚠ {warning}", fg="yellow"))

    # Display failed segments summary
    if result.failed_segments:
        click.echo(f"\nFailed segments ({len(result.failed_segments)}):")
        for failure in result.failed_segments:
            click.echo(click.style(f"  ✗ {failure}", fg="red"))


if __name__ == "__main__":
    main()
