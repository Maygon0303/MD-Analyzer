"""Desktop launcher — starts Streamlit in background, opens native window."""
import sys
import threading
import time
import webview


def start_streamlit():
    """Run streamlit server in this thread (daemon = auto-kill on exit)."""
    import streamlit.web.bootstrap as bootstrap
    from streamlit import config as _config

    _config.set_option("server.headless", True)
    _config.set_option("browser.gatherUsageStats", False)

    bootstrap.run(
        main_script_path=r"F:\NEW Projection\MD-Analyzer\app.py",
        is_hello=False,
        args=[],
        flag_options={},
    )


def main():
    # Start Streamlit in background
    server_thread = threading.Thread(target=start_streamlit, daemon=True)
    server_thread.start()

    # Wait for server to be ready
    url = "http://localhost:8501"
    print("Starting server...", end="", flush=True)
    for _ in range(30):  # timeout after ~15s
        try:
            import urllib.request
            urllib.request.urlopen(url)
            break
        except Exception:
            time.sleep(0.5)
    else:
        print("\nWARNING: Server didn't respond, opening anyway...")

    print(" ready.")

    # Open native desktop window (uses Edge WebView2 on Windows)
    webview.create_window(
        title="MD Analyzer",
        url=url,
        width=1400,
        height=900,
        resizable=True,
        min_size=(900, 600),
    )
    webview.start()


if __name__ == "__main__":
    main()
