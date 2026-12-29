"""Tests for the loopback security enforcement in main.py.

The server must only be reachable from the local machine. These tests verify
that _is_loopback correctly identifies loopback addresses and rejects others.
"""
import pytest
from server.main import _is_loopback


class TestLoopbackRecognition:
    def test_ipv4_loopback(self):
        assert _is_loopback("127.0.0.1") is True

    def test_localhost_alias(self):
        assert _is_loopback("localhost") is True

    def test_ipv6_loopback(self):
        assert _is_loopback("::1") is True

    def test_loopback_uppercase(self):
        assert _is_loopback("LOCALHOST") is False  # case-sensitive, only exact "localhost"


class TestNonLoopbackRejected:
    def test_private_network(self):
        assert _is_loopback("192.168.1.1") is False

    def test_public_ip(self):
        assert _is_loopback("8.8.8.8") is False

    def test_domain_name(self):
        assert _is_loopback("example.com") is False

    def test_wildcard_address(self):
        assert _is_loopback("0.0.0.0") is False

    def test_empty_string(self):
        assert _is_loopback("") is False

    def test_invalid_ip(self):
        assert _is_loopback("999.999.999.999") is False

    def test_random_host(self):
        assert _is_loopback("my-laptop.local") is False