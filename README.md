# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It flexibly transforms unconstrained pre-writing materials (ideas and experimental logs) into submission-ready LaTeX manuscripts, including comprehensive literature synthesis and generated visuals, such as plots and conceptual diagrams.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and plotting to close the gap between raw research materials and submission ready papers.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Comprehensive Literature Synthesis**: Automatically searches, prioritizes, and integrates relevant literature into the manuscript.
- **Visuals Generation**: Generates plots and supports the inclusion of conceptual diagrams.
- **LaTeX Automation**: Produces submission-ready LaTeX manuscripts adhering to target conference templates.

## Installation

1.  **Environment Setup**: The project relies on a Conda environment named `paper_orchestra`. You can set up a similar environment with Python 3.11 and install the required dependencies.
    ```bash
    conda create -n paper_orchestra python=3.11
    conda activate paper_orchestra
    pip install -r requirements.txt
    ```

2.  **Environment Variables**: Create a `.env` file in the root of the project and add your API keys:
    ```env
    # Add keys if you have them, otherwise leave them empty
    # You need to specify related keys if you want to use the model
    # For example, if you want to use Gemini models, you need to specify either VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, or GEMINI_API_KEY
    # If you want to use OpenAI models, you need to specify OPENAI_API_KEY
    # If you want to use GitHub Copilot models, you need to specify COPILOT_GITHUB_TOKEN (see "Running on GitHub Copilot" below)
    
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
    OPENAI_API_KEY=your_openai_api_key
    VERTEX_AI_PROJECT=your_vertex_ai_project
    VERTEX_AI_LOCATION=your_vertex_ai_location
    GEMINI_API_KEY=your_gemini_api_key
    COPILOT_GITHUB_TOKEN=your_github_oauth_token

    # if you want to run demo and send emails to yourself at the end, set these 2 fields as well
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

## Dataset

The dataset used for paper generation is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

## Usage

You can run the paper generation pipeline using the provided bash script or directly via the Python CLI.

### Using the Bash Script
```bash
./paper_writing_cli.sh
```

### Using the Python CLI directly
```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true
```

To resume an interrupted run, rerun the same command with `--resume`:
```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true \
  --resume
```

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (e.g., idea and experimental log).
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template (e.g., `templates/cvpr2025`).
*   `--output_dir`: Directory to output the generated paper. If not specified, an automatic folder with a timestamp is created.
*   `--use_plotting`: Enable the plotting agent workflow to generate figures from code (Default: `False`).
*   `--resume`: Reuse the stages that a previous run in `--output_dir` completed. A stage whose inputs or settings changed runs again, along with the stages that depend on it. Requires `--output_dir`. `--research_cutoff` defaults to the current month, so pass the first run's value when resuming in a later month or every stage reruns.
*   `--writer_model_name`: LLM for writer and literature agents.
*   `--reflection_model_name`: LLM for reflection agents.
*   `--reviewer_model_name`: LLM that reviews each refinement round and judges whether a revision beats the version it replaces. A revision is kept only when this model prefers it in both presentation orders, after reading both versions and the experimental log. If you leave it out, a Gemini reflection model is judged by `gemini-3-flash-preview`, and any other reflection model judges itself. For a judge from another model family, pass one, such as `copilot:claude-sonnet-5.5` for a GPT reflection model. When the reviewer and the reflection model are the same model, the run prints a warning and records in `run_report.json` that the judge was not independent.
*   `--plotting_model_name`: LLM for the plotting agent.
*   `--image_model_name`: Image generation model for diagrams. Only Gemini image models work here.

Model flags accept a provider prefix, such as `copilot:claude-sonnet-5.5`. See [Running on GitHub Copilot](#running-on-github-copilot).

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

## Running on GitHub Copilot

PaperOrchestra can send its model calls to the models on your GitHub Copilot plan, through the [GitHub Copilot SDK](https://github.com/microsoft/copilot-sdk). Gemini stays the default. Two steps still need Gemini credentials. The literature search uses Google Search grounding on `gemini-3-flash-preview`, and diagram generation needs a Gemini image model.

### Install and sign in

```bash
pip install microsoft-copilot-sdk==2.0.16
python -m copilot download-runtime  # optional, the first call downloads it otherwise
export COPILOT_GITHUB_TOKEN="$(env -u GH_TOKEN -u GITHUB_TOKEN gh auth token)"
```

The SDK runs a Copilot runtime that it downloads from GitHub releases on first use. Each attempt gives the runtime 5 minutes to download and start, so on a slow connection, run the download command first. Set `COPILOT_CLI_PATH` to use a runtime you already have.

The token can also go in `.env`. `gh` prefers `GH_TOKEN` and `GITHUB_TOKEN` over its stored login, so `env -u GH_TOKEN -u GITHUB_TOKEN` makes `gh auth token` print the OAuth token from your `gh auth login` rather than a token already set in your shell, which may belong to another account. When `COPILOT_GITHUB_TOKEN` is set, PaperOrchestra hands it to the runtime as the only login, so a rejected token stops the run instead of quietly using another account. With no `COPILOT_GITHUB_TOKEN`, the runtime falls back to `GH_TOKEN`, `GITHUB_TOKEN` or your `gh auth login` session. Classic `ghp_` personal access tokens do not work.

`copilot login` on its own is not enough. PaperOrchestra starts the runtime in the SDK's empty mode, which keeps your Copilot CLI skills, instructions and MCP servers out of every prompt. Empty mode also keeps the runtime away from the keychain where `copilot login` stores its credentials.

To check the setup, run this from the repository root.

```bash
python -c 'from utils import llm; print(llm.generate("copilot:claude-haiku-5.5", ["Reply with the word ready."]))'
```

It prints `Using GitHub Copilot as <login> (<auth type>).` and then the reply. A pipeline run prints the same line at its first Copilot call, so you can see which account the calls bill to.

### Choose models

Every model flag takes a model string, and a prefix picks the provider.

| Model string | Provider |
|---|---|
| `copilot:<model>` | GitHub Copilot |
| `gemini:<model>` | Gemini |
| `openai:<model>` | OpenAI |
| `<model>` with no prefix | OpenAI if the name contains `gpt`, `o1` or `o3`, otherwise Gemini |

The defaults are unchanged. A model string with an unknown prefix fails when a step first uses it, before that step calls a model. A Copilot model that your account cannot use, or that your organization has disabled, fails with the list of models it can use.

This run puts the text and vision steps on Copilot.

```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir templates/cvpr2025 \
  --writer_model_name copilot:claude-opus-5.5 \
  --reflection_model_name copilot:gpt-6.3-astra \
  --reviewer_model_name copilot:claude-sonnet-5.5 \
  --use_plotting true \
  --plotting_model_name copilot:claude-sonnet-5.5
```

The reviewer is a Claude model, so a model from another family judges the GPT reflection model's revisions.

Leave `--image_model_name` on its Gemini default. Copilot models cannot generate images, so with a `copilot:` image model each diagram fails before it calls a model, and the plots still come out.

### What works differently on Copilot

*   **Temperature.** Copilot has no temperature setting. Calls that set one run at the model's default, and the first such call prints a warning.
*   **PDFs.** A Copilot model gets a PDF as its extracted text plus up to 15 page images rendered at 72 dpi. A model without vision gets the text alone. This applies to the refinement step, which reviews the compiled paper, and to the PDF autoraters.
*   **Images inside a prompt.** Copilot takes images as attachments, so the prompt text marks where each image was with `[image 1]`, `[image 2]` and so on. Images must be PNG, JPEG, WebP or GIF, because Copilot leaves out any other type. PaperOrchestra checks each image's bytes rather than its file name, and a call that includes another type fails before it reaches Copilot.
*   **No tools and no memory.** Each call opens a new session with tools turned off and the agent's system prompt in place of Copilot's, and deletes the session when the call ends.
*   **Grounded search and image generation.** These stay on Gemini. A call that asks a Copilot model for either fails with an error that names the missing capability.

### Limits and retries

These limits are constants in `utils/llm/_copilot.py`.

*   `MAX_CONCURRENT_TURNS = 4`. At most four Copilot calls run at once in a process, and other threads wait for a free slot.
*   `TURN_TIMEOUT_S = 900`. A call that runs longer than 15 minutes is aborted and retried.
*   Each model runs at its default reasoning effort.

If the Copilot runtime exits or stops answering, PaperOrchestra stops it and starts a new one, which checks the login and the model list again. Calls caught on the old runtime fail that attempt and retry on the new one.

Copilot calls follow the retry policy that every provider shares. A call gets up to 5 attempts, with waits of 0, 5, 10 and 20 seconds between them. When the service asks for a longer wait, the call waits that long, up to 5 minutes, and a request to wait longer than that fails the call. Errors that a retry cannot fix, such as a bad request, missing access or a token limit, stop at once.

### Billing

Copilot calls bill to the Copilot plan of the account that owns the token. On a Copilot Business or Enterprise seat, that is the organization or enterprise that assigned the seat, under its premium request policy. Each attempt, retries included, is a separate premium request at that model's rate. Literature search and diagrams still bill to your Gemini API key or Vertex AI project.

## Project Structure

*   `autoraters/`: Contains scripts for automated evaluation.
*   `methods/`: Core logic for agents and pipeline execution.
*   `templates/`: LaTeX templates for target conferences, you can add your own template by creating a new subfolder under this directory.
*   `utils/`: Utility functions for API calls, PDF handling, etc.
*   `utils/llm/`: One interface for model calls, with Gemini, OpenAI and GitHub Copilot providers.

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.
