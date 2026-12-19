# Colab Uncensored LLM Benchmark Lab

## 1. Welcome

Run a reproducible 14B model benchmark in Google Colab with a simple, guided
interface. The benchmark engine handles downloads, CUDA checks, recovery,
scoring and report creation for you.

**GPU:** Google Colab NVIDIA T4 (15 GB VRAM) recommended. Models are downloaded
only into the Colab runtime; nothing is downloaded to your computer.

## Start here

1. In Colab, choose **Runtime > Change runtime type > T4 GPU** and save.
2. Choose **Runtime > Run all** once to prepare the application. This setup
   installs only missing dependencies and does not download model weights.
3. Use the controls below to select a model and test set, then click
   **RUN BENCHMARK**.
4. Review the results and download CSV or JSON reports.

You do not need to upload JSON files, edit Python, or use a terminal. The test
suite and configuration are retrieved from this project automatically.
