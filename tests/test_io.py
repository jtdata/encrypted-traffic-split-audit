import pytest

from etaudit.io import parse_file_name


def test_parse_vpn_and_application():
    assert parse_file_name("vpn_skype-chat_capture14.pcap") == {
        "app": "skype-chat",
        "category": "CHAT",
        "vpn": True,
    }
    assert parse_file_name("nonvpn_scp_long_capture1.pcap")["category"] == "FILE_TRANSFER"
    assert parse_file_name("nonvpn_scp_long_capture1.pcap")["vpn"] is False


def test_unknown_application_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        parse_file_name("vpn_zoom_capture1.pcap")
