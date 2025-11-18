---
title: "Monitor"
excerpt: "Monitor your model's training metrics live and log for future analysis"
tags: profiling performance-tuning
---

In this tutorial, we introduce the DeepSpeed Monitor and provide examples of its usage.

  - [Overview](#overview)
  - [Built-in Dashboard](#built-in-dashboard)
  - [Usage](#usage)

## Overview

Monitoring model and system metrics during training is vital to ensure hardware resources are fully utilized. The DeepSpeed Monitor enables live logging of metrics through one or more monitoring backends such as the **built-in Dashboard**, PyTorch's [TensorBoard](https://pytorch.org/docs/1.8.0/tensorboard.html), [WandB](https://docs.wandb.ai/quickstart), [Comet](https://www.comet.com/site/?utm_source=deepseed&utm_medium=docs&utm_content=tutorial) and simple CSV files.

## Built-in Dashboard

The DeepSpeed Dashboard is a lightweight, built-in monitoring solution that provides real-time training visualization without requiring external tools or accounts. Simply enable it in your configuration and open a web browser to view your training metrics.

### Quick Start

Add the following to your DeepSpeed configuration:

```json
{
  "dashboard": {
    "enabled": true,
    "port": 8080
  }
}
```

Then run your training script and open `http://localhost:8080` in your browser to see real-time metrics.

### Features

- **Zero Setup**: No installation of external packages or account creation required
- **Real-time Updates**: Live metric visualization with configurable update intervals
- **Interactive Charts**: Plotly-powered charts for loss, learning rate, throughput, and timing
- **Offline Support**: Works in air-gapped environments without internet access
- **Lightweight**: Minimal CPU and memory overhead

### Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable the dashboard server |
| `port` | `8080` | Port number for the HTTP server |
| `host` | `localhost` | Host address (`localhost` for local-only, `0.0.0.0` for external access) |
| `update_interval_ms` | `1000` | UI update interval in milliseconds |
| `max_history` | `10000` | Maximum data points kept per metric |
| `open_browser` | `false` | Automatically open browser on startup |

### Example Configuration

```json
{
  "dashboard": {
    "enabled": true,
    "port": 9090,
    "host": "0.0.0.0",
    "update_interval_ms": 500,
    "max_history": 5000,
    "open_browser": true
  }
}
```

### Security Note

By default, the dashboard binds to `localhost` and is only accessible from the local machine. If you set `host` to `0.0.0.0`, the dashboard will be accessible from other machines on the network. Use this setting with caution in shared environments.

Below is a live monitoring view for TensorBoard:

![TensorBoard Example Output](/assets/images/tensorboard_monitor.PNG){: .align-center}

Below is a live monitoring view for WandB:

![WandB Example Output](/assets/images/wandb_monitor.PNG){: .align-center}

Below is a live monitoring view for Comet:

![CometML Example Output](/assets/images/comet_monitor.png){: .align-center}

## Usage

The DeepSpeed Monitor is configured within the deepspeed [configuration file](/docs/config-json/#monitoring-module). DeepSpeed will automatically monitor key training metrics, including those tracked with the `wall_clock_breakdown` configuration option. In addition, users can log their own custom events and metrics.

  - [Automatic Monitoring](#automatic-monitoring)
  - [Custom Monitoring](#custom-monitoring)

### Automatic Monitoring

When using DeepSpeed for model training, the Monitor can be configured in the DeepSpeed [configuration file](/docs/config-json/#monitoring-module). No explicit API calls are needed to use the Monitor. The Monitor can be enabled by adding the following field to DeepSpeed's configuration json file. Refer to [Monitoring](/docs/config-json/#monitoring-module) for details.

```json
{
  "dashboard": {
    "enabled": true,
    "port": 8080
  },
  "tensorboard": {
    "enabled": true,
    "output_path": "output/ds_logs/",
    "job_name": "train_bert"
  },
  "wandb": {
    "enabled": true,
    "team": "my_team",
    "group": "my_group",
    "project": "my_project"
  },
  "comet": {
    "enabled": true,
    "project": "my_project",
    "experiment_name": "my_experiment"
  },
  "csv_monitor": {
    "enabled": true,
    "output_path": "output/ds_logs/",
    "job_name": "train_bert"
  }
}
```

DeepSpeed will automatically log to all available and enabled monitoring backends listed in the config, and will generate live monitoring views such as those listed above.

### Custom Monitoring

In addition to automatic monitoring, users can log their own custom metrics in client scripts. Currently, there are two ways to initialize Monitor objects:

1. (Recommended) - Create a `MonitorMaster(ds_config.monitor_config)` object, which automatically initializes all monitor backends present in the DeepSpeed configuration
2. Create a specific `TensorBoardMonitor(ds_config.monitor_config)`, `WandbMonitor(ds_config.monitor_config)`, `csvMonitor(ds_config.monitor_config)` object which will only initialize a specific monitor backend present in the DeepSpeed configuration


The steps to create a custom monitor are as follows:

1. Add import to your desired Monitor
2. Initialize monitor with DeepSpeed config's `monitor_config`
3. Create a list of one or more 3-tuples in the format `[("label", value, ds_engine.global_samples), ...]`\*
4. Call `monitor.write_events` on the list from step 3

\* Note - Some Monitor backends don't support mixed sample values. Be sure to use your DeepSpeed engine object's `global_samples` attribute in each 3-tuple

For example usage, see the following modified [DeepSpeedExamples/cifar](https://github.com/deepspeedai/DeepSpeedExamples/tree/master/cifar) example:

```python
# Step 1: Import monitor (and DeepSpeed config, if needed)
from deepspeed.monitor.monitor import MonitorMaster
from deepspeed.runtime.config import DeepSpeedConfig

# Step 2: Initialized monitor with DeepSpeed config (get DeepSpeed config object, if needed)
ds_config = DeepSpeedConfig("ds_config.json")
monitor = MonitorMaster(ds_config.monitor_config)

for epoch in range(2):

    running_loss = 0.0
    for i, data in enumerate(trainloader):
        pre = time.time()
        inputs, labels = data[0].to(model_engine.local_rank), data[1].to(
            model_engine.local_rank)
        if fp16:
            inputs = inputs.half()
        outputs = model_engine(inputs)
        loss = criterion(outputs, labels)

        model_engine.backward(loss)
        model_engine.step()
        post = time.time()
        # Step 3: Create list of 3-tuple records (single entry in this case)
        events = [("Time per step", post-pre, model_engine.global_samples)]
        # Step 4: Call monitor.write_events on the list from step 3
        monitor.write_events(events)
```
