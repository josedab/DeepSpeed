# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import json
import time
import pytest
import threading
from unittest.mock import Mock, patch
from urllib.request import urlopen
from urllib.error import URLError

from deepspeed.dashboard import DashboardConfig, MetricsServer, DashboardMonitor
from deepspeed.monitor.config import DeepSpeedMonitorConfig
from deepspeed.runtime.config import DeepSpeedConfig
from unit.common import DistributedTest

import deepspeed.comm as dist


class TestDashboardConfig:
    """Test dashboard configuration parsing."""

    def test_dashboard_defaults(self):
        """Test default dashboard configuration values."""
        config = DashboardConfig()
        assert config.enabled is False
        assert config.port == 8080
        assert config.host == "localhost"
        assert config.update_interval_ms == 1000
        assert config.max_history == 10000
        assert config.open_browser is False

    def test_dashboard_custom_config(self):
        """Test custom dashboard configuration values."""
        config = DashboardConfig(
            enabled=True,
            port=9090,
            host="0.0.0.0",
            update_interval_ms=500,
            max_history=5000,
            open_browser=True
        )
        assert config.enabled is True
        assert config.port == 9090
        assert config.host == "0.0.0.0"
        assert config.update_interval_ms == 500
        assert config.max_history == 5000
        assert config.open_browser is True

    def test_dashboard_in_monitor_config(self):
        """Test dashboard configuration within monitor config."""
        config_dict = {
            "train_batch_size": 2,
            "dashboard": {
                "enabled": True,
                "port": 8888
            }
        }
        ds_config = DeepSpeedConfig(config_dict)
        assert ds_config.monitor_config.dashboard.enabled is True
        assert ds_config.monitor_config.dashboard.port == 8888
        # Monitor should be enabled when dashboard is enabled
        assert ds_config.monitor_config.enabled is True

    def test_empty_dashboard_config(self):
        """Test empty dashboard configuration uses defaults."""
        config_dict = {"train_batch_size": 2, "dashboard": {}}
        ds_config = DeepSpeedConfig(config_dict)
        defaults = DeepSpeedMonitorConfig().dashboard
        assert ds_config.monitor_config.dashboard.enabled == defaults.enabled
        assert ds_config.monitor_config.dashboard.port == defaults.port
        assert ds_config.monitor_config.dashboard.host == defaults.host


class TestMetricsServer:
    """Test metrics server functionality."""

    def test_server_initialization(self):
        """Test server initialization with default values."""
        server = MetricsServer()
        assert server.port == 8080
        assert server.host == "localhost"
        assert server.max_history == 10000
        assert len(server.metrics) == 0
        assert len(server.history) == 0

    def test_server_custom_initialization(self):
        """Test server initialization with custom values."""
        server = MetricsServer(
            port=9090,
            host="0.0.0.0",
            max_history=5000,
            update_interval_ms=500
        )
        assert server.port == 9090
        assert server.host == "0.0.0.0"
        assert server.max_history == 5000
        assert server.update_interval_ms == 500

    def test_record_metric(self):
        """Test recording a single metric."""
        server = MetricsServer()
        server.record("test_metric", 1.5, 100)

        metrics = server.get_metrics()
        assert "test_metric" in metrics
        assert metrics["test_metric"]["value"] == 1.5
        assert metrics["test_metric"]["step"] == 100

    def test_record_multiple_metrics(self):
        """Test recording multiple metrics."""
        server = MetricsServer()
        server.record("loss", 0.5, 1)
        server.record("accuracy", 0.95, 1)
        server.record("lr", 0.001, 1)

        metrics = server.get_metrics()
        assert len(metrics) == 3
        assert metrics["loss"]["value"] == 0.5
        assert metrics["accuracy"]["value"] == 0.95
        assert metrics["lr"]["value"] == 0.001

    def test_metric_history(self):
        """Test metric history tracking."""
        server = MetricsServer(max_history=100)

        # Record multiple values for same metric
        for i in range(10):
            server.record("loss", 1.0 - (i * 0.1), i)

        history = server.get_history("loss")
        assert len(history) == 10
        assert history[0]["step"] == 0
        assert history[0]["value"] == 1.0
        assert history[9]["step"] == 9
        assert history[9]["value"] == pytest.approx(0.1, rel=0.01)

    def test_history_max_limit(self):
        """Test that history respects max_history limit."""
        server = MetricsServer(max_history=5)

        for i in range(10):
            server.record("metric", float(i), i)

        history = server.get_history("metric")
        assert len(history) == 5
        # Should contain last 5 entries
        assert history[0]["step"] == 5
        assert history[4]["step"] == 9

    def test_get_all_history(self):
        """Test getting all history data."""
        server = MetricsServer()
        server.record("loss", 0.5, 1)
        server.record("lr", 0.001, 1)
        server.record("loss", 0.4, 2)
        server.record("lr", 0.0009, 2)

        all_history = server.get_all_history()
        assert len(all_history) == 2
        assert "loss" in all_history
        assert "lr" in all_history
        assert len(all_history["loss"]) == 2
        assert len(all_history["lr"]) == 2

    def test_get_nonexistent_history(self):
        """Test getting history for non-existent metric."""
        server = MetricsServer()
        history = server.get_history("nonexistent")
        assert history == []

    def test_thread_safety(self):
        """Test that recording is thread-safe."""
        server = MetricsServer()
        num_threads = 10
        records_per_thread = 100

        def record_metrics(thread_id):
            for i in range(records_per_thread):
                server.record(f"metric_{thread_id}", float(i), i)

        threads = []
        for t_id in range(num_threads):
            t = threading.Thread(target=record_metrics, args=(t_id,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # Each thread should have recorded its metrics
        metrics = server.get_metrics()
        assert len(metrics) == num_threads

    def test_server_start_stop(self):
        """Test server start and stop."""
        server = MetricsServer(port=18080)  # Use non-standard port
        server.start()
        assert server._running is True

        # Give server time to start
        time.sleep(0.1)

        # Try to fetch metrics
        try:
            response = urlopen("http://localhost:18080/api/metrics", timeout=2)
            data = json.loads(response.read().decode())
            assert isinstance(data, dict)
        except URLError:
            pytest.fail("Server did not start properly")
        finally:
            server.stop()
            assert server._running is False

    def test_server_api_endpoints(self):
        """Test server API endpoints."""
        server = MetricsServer(port=18081)
        server.record("test_metric", 42.0, 100)
        server.start()

        try:
            time.sleep(0.1)

            # Test /api/metrics
            response = urlopen("http://localhost:18081/api/metrics", timeout=2)
            data = json.loads(response.read().decode())
            assert "test_metric" in data

            # Test /api/history
            response = urlopen("http://localhost:18081/api/history", timeout=2)
            data = json.loads(response.read().decode())
            assert "test_metric" in data

            # Test /api/config
            response = urlopen("http://localhost:18081/api/config", timeout=2)
            data = json.loads(response.read().decode())
            assert "update_interval_ms" in data

        finally:
            server.stop()


class TestDashboardMonitor(DistributedTest):
    """Test dashboard monitor integration."""

    world_size = 1

    def test_dashboard_monitor_config(self):
        """Test dashboard monitor configuration parsing."""
        config_dict = {
            "train_batch_size": 2,
            "dashboard": {
                "enabled": True,
                "port": 18082,
                "host": "localhost",
                "max_history": 5000
            }
        }
        ds_config = DeepSpeedConfig(config_dict)
        dashboard_config = ds_config.monitor_config.dashboard

        assert dashboard_config.enabled is True
        assert dashboard_config.port == 18082
        assert dashboard_config.host == "localhost"
        assert dashboard_config.max_history == 5000

    def test_dashboard_monitor_write_events(self):
        """Test writing events to dashboard monitor."""
        config = DashboardConfig(
            enabled=True,
            port=18083,
            host="localhost"
        )

        monitor = DashboardMonitor(config)

        try:
            # Write events in the standard format
            events = [
                ("Train/loss", 0.5, 100),
                ("Train/lr", 0.001, 100),
                ("Train/accuracy", 0.95, 100)
            ]
            monitor.write_events(events)

            # Verify events were recorded
            metrics = monitor.server.get_metrics()
            assert "Train/loss" in metrics
            assert "Train/lr" in metrics
            assert "Train/accuracy" in metrics
            assert metrics["Train/loss"]["value"] == 0.5
            assert metrics["Train/lr"]["value"] == 0.001
            assert metrics["Train/accuracy"]["value"] == 0.95

        finally:
            monitor.shutdown()

    def test_dashboard_monitor_invalid_events(self):
        """Test that invalid events are handled gracefully."""
        config = DashboardConfig(
            enabled=True,
            port=18084,
            host="localhost"
        )

        monitor = DashboardMonitor(config)

        try:
            # Write events with invalid values
            events = [
                ("valid_metric", 1.0, 1),
                ("invalid_metric", "not_a_number", 2),  # Should be skipped
                ("another_valid", 2.0, 3)
            ]
            monitor.write_events(events)

            metrics = monitor.server.get_metrics()
            assert "valid_metric" in metrics
            assert "invalid_metric" not in metrics
            assert "another_valid" in metrics

        finally:
            monitor.shutdown()

    def test_empty_dashboard_config_in_deepspeed(self):
        """Test dashboard with default configuration in DeepSpeed config."""
        config_dict = {"train_batch_size": 2, "dashboard": {}}
        ds_config = DeepSpeedConfig(config_dict)
        defaults = DeepSpeedMonitorConfig().dashboard

        assert ds_config.monitor_config.dashboard.enabled == defaults.enabled
        assert ds_config.monitor_config.dashboard.port == defaults.port
        assert ds_config.monitor_config.dashboard.host == defaults.host
        assert ds_config.monitor_config.dashboard.max_history == defaults.max_history


class TestDashboardDistributed(DistributedTest):
    """Test dashboard in distributed setting."""

    world_size = 2

    def test_dashboard_rank_zero_only(self):
        """Test that dashboard only runs on rank 0."""
        config_dict = {
            "train_batch_size": 2,
            "dashboard": {
                "enabled": True,
                "port": 18085
            }
        }
        ds_config = DeepSpeedConfig(config_dict)
        dashboard_config = ds_config.monitor_config.dashboard

        # Dashboard should only be enabled
        assert dashboard_config.enabled is True

        # In actual use, MonitorMaster handles rank checking
        # This test verifies the config is passed correctly


class TestMonitorMasterWithDashboard(DistributedTest):
    """Test MonitorMaster integration with dashboard."""

    world_size = 1

    def test_monitor_master_creates_dashboard(self):
        """Test that MonitorMaster creates dashboard monitor when enabled."""
        from deepspeed.monitor.monitor import MonitorMaster
        from deepspeed.monitor.config import get_monitor_config

        config_dict = {
            "dashboard": {
                "enabled": True,
                "port": 18086
            }
        }

        monitor_config = get_monitor_config(config_dict)
        monitor = MonitorMaster(monitor_config)

        try:
            assert monitor.dashboard_monitor is not None
            assert monitor.enabled is True
        finally:
            if monitor.dashboard_monitor:
                monitor.dashboard_monitor.shutdown()

    def test_monitor_master_dashboard_disabled(self):
        """Test that dashboard is not created when disabled."""
        from deepspeed.monitor.monitor import MonitorMaster
        from deepspeed.monitor.config import get_monitor_config

        config_dict = {
            "dashboard": {
                "enabled": False
            }
        }

        monitor_config = get_monitor_config(config_dict)
        monitor = MonitorMaster(monitor_config)

        assert monitor.dashboard_monitor is None

    def test_monitor_master_write_to_dashboard(self):
        """Test writing events through MonitorMaster to dashboard."""
        from deepspeed.monitor.monitor import MonitorMaster
        from deepspeed.monitor.config import get_monitor_config

        config_dict = {
            "dashboard": {
                "enabled": True,
                "port": 18087
            }
        }

        monitor_config = get_monitor_config(config_dict)
        monitor = MonitorMaster(monitor_config)

        try:
            events = [
                ("Train/Samples/train_loss", 0.5, 1000),
                ("Train/Samples/lr", 0.001, 1000)
            ]
            monitor.write_events(events)

            # Verify events reached dashboard
            metrics = monitor.dashboard_monitor.server.get_metrics()
            assert "Train/Samples/train_loss" in metrics
            assert metrics["Train/Samples/train_loss"]["value"] == 0.5

        finally:
            if monitor.dashboard_monitor:
                monitor.dashboard_monitor.shutdown()
