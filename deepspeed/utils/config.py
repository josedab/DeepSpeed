# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from deepspeed.runtime.config_utils import DeepSpeedConfigModel

#########################################
# Timers
#########################################
# Timers. By default, timers are enabled.
# Users can configure in ds_config.json as below example:
TIMERS_FORMAT = '''
Timers should be enabled as:
"timers": {
  "throughput": {
    "enabled": true,
    "synchronized": true
  }
}
'''

TIMERS = "timers"
TIMERS_THROUGHPUT = "throughput"


def get_timers_config(param_dict):
    if param_dict and TIMERS in param_dict and TIMERS_THROUGHPUT in param_dict[TIMERS]:
        timers_config_dict = param_dict[TIMERS][TIMERS_THROUGHPUT]
    else:
        timers_config_dict = {}
    return DeepSpeedThroughputTimerConfig(**timers_config_dict)


class DeepSpeedThroughputTimerConfig(DeepSpeedConfigModel):
    """ Configure throughput timers """

    enabled: bool = True
    """ Turn on/off throughput timers """

    synchronized: bool = True
    """ Whether to synchronize a device when measuring the time.
        Synchronizing a device is required to produce the most accurate timer measurements.
        However, this comes at the expense of performance degradation. The CPU timer provides
        sufficient accuracy in many cases.
      """


#########################################
# Structured Logging
#########################################
# Structured (JSON) logging for better debugging, monitoring, and log aggregation.
# Users can configure in ds_config.json as below example:
STRUCTURED_LOGGING_FORMAT = '''
Structured logging should be enabled as:
"logging": {
  "structured": true,
  "format": "json",
  "correlation_id": "training-run-001",
  "include_hostname": true,
  "log_level": "INFO",
  "log_sampling": {
    "enabled": false,
    "rate": 0.1
  }
}
'''

LOGGING = "logging"
STRUCTURED_LOGGING = "structured"
STRUCTURED_LOGGING_DEFAULT = False

STRUCTURED_LOGGING_FORMAT_KEY = "format"
STRUCTURED_LOGGING_FORMAT_DEFAULT = "json"

STRUCTURED_LOGGING_CORRELATION_ID = "correlation_id"
STRUCTURED_LOGGING_CORRELATION_ID_DEFAULT = None

STRUCTURED_LOGGING_INCLUDE_HOSTNAME = "include_hostname"
STRUCTURED_LOGGING_INCLUDE_HOSTNAME_DEFAULT = False

STRUCTURED_LOGGING_LOG_LEVEL = "log_level"
STRUCTURED_LOGGING_LOG_LEVEL_DEFAULT = "INFO"

STRUCTURED_LOGGING_SAMPLING = "log_sampling"
STRUCTURED_LOGGING_SAMPLING_ENABLED = "enabled"
STRUCTURED_LOGGING_SAMPLING_ENABLED_DEFAULT = False
STRUCTURED_LOGGING_SAMPLING_RATE = "rate"
STRUCTURED_LOGGING_SAMPLING_RATE_DEFAULT = 1.0


class DeepSpeedStructuredLoggingSamplingConfig(DeepSpeedConfigModel):
    """ Configure log sampling for high-frequency events """

    enabled: bool = STRUCTURED_LOGGING_SAMPLING_ENABLED_DEFAULT
    """ Turn on/off log sampling """

    rate: float = STRUCTURED_LOGGING_SAMPLING_RATE_DEFAULT
    """ Sampling rate (0.0 to 1.0) for log entries """


class DeepSpeedStructuredLoggingConfig(DeepSpeedConfigModel):
    """ Configure structured (JSON) logging for DeepSpeed """

    enabled: bool = STRUCTURED_LOGGING_DEFAULT
    """ Turn on/off structured logging. When disabled, standard text logging is used. """

    format: str = STRUCTURED_LOGGING_FORMAT_DEFAULT
    """ Log format. Currently only 'json' is supported. """

    correlation_id: str = None
    """ Correlation ID for tracing operations across ranks. Auto-generated if not provided. """

    include_hostname: bool = STRUCTURED_LOGGING_INCLUDE_HOSTNAME_DEFAULT
    """ Whether to include hostname in log entries """

    log_level: str = STRUCTURED_LOGGING_LOG_LEVEL_DEFAULT
    """ Log level for structured logging (DEBUG, INFO, WARNING, ERROR, CRITICAL) """

    sampling: DeepSpeedStructuredLoggingSamplingConfig = None
    """ Log sampling configuration for high-frequency events """

    def __init__(self, **data):
        if 'sampling' not in data or data['sampling'] is None:
            data['sampling'] = DeepSpeedStructuredLoggingSamplingConfig()
        elif isinstance(data['sampling'], dict):
            data['sampling'] = DeepSpeedStructuredLoggingSamplingConfig(**data['sampling'])
        super().__init__(**data)


def get_structured_logging_config(param_dict):
    """Get the structured logging configuration from the parameter dictionary.

    Args:
        param_dict: DeepSpeed configuration dictionary

    Returns:
        DeepSpeedStructuredLoggingConfig: The structured logging configuration
    """
    if param_dict and LOGGING in param_dict:
        logging_config_dict = param_dict[LOGGING]
        # Convert 'structured' to 'enabled' if using shorthand
        if STRUCTURED_LOGGING in logging_config_dict:
            structured_val = logging_config_dict.pop(STRUCTURED_LOGGING)
            if isinstance(structured_val, bool):
                logging_config_dict['enabled'] = structured_val
            elif isinstance(structured_val, dict):
                logging_config_dict = structured_val
    else:
        logging_config_dict = {}
    return DeepSpeedStructuredLoggingConfig(**logging_config_dict)
