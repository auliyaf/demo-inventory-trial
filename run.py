#!/usr/bin/env python3
"""
Clean startup script for RAG Inventory Chatbot
Eliminates ScriptRunContext warnings and handles port detection properly
"""

import subprocess
import sys
import os
import socket
import time
import threading

def setup_clean_environment():
    """Set up environment variables to eliminate warnings"""
    env_vars = {
        # Streamlit settings
        'STREAMLIT_SERVER_HEADLESS': 'true',
        'STREAMLIT_SERVER_ENABLE_CORS': 'false', 
        'STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION': 'false',
        'STREAMLIT_BROWSER_GATHER_USAGE_STATS': 'false',
        'STREAMLIT_SERVER_FILE_WATCHER_TYPE': 'none',
        'STREAMLIT_GLOBAL_DEVELOP_MODE': 'false',
        
        # Python warnings
        'PYTHONWARNINGS': 'ignore',
        'TF_CPP_MIN_LOG_LEVEL': '3',
        
        # Suppress specific warnings
        'STREAMLIT_SERVER_RUN_ON_SAVE': 'false',
        'STREAMLIT_SERVER_ALLOW_RUN_ON_SAVE': 'false'
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value

def find_available_port(start_port=8501, max_attempts=10):
    """Find an available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(('localhost', port))
                return port
        except OSError:
            continue
    
    raise RuntimeError(f"Could not find available port in range {start_port}-{start_port + max_attempts}")

def check_if_running(port):
    """Check if port is already in use"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            result = sock.connect_ex(('localhost', port))
            return result == 0
    except:
        return False

def kill_existing_streamlit():
    """Kill existing streamlit processes"""
    try:
        if os.name == 'nt':  # Windows
            subprocess.run(['taskkill', '/f', '/im', 'streamlit.exe'], 
                         capture_output=True, text=True)
        else:  # Unix/Linux/Mac
            subprocess.run(['pkill', '-f', 'streamlit'], 
                         capture_output=True, text=True)
        time.sleep(2)
    except:
        pass

def run_streamlit_app():
    """Launch the Streamlit app with optimized settings"""
    
    # Setup clean environment first
    setup_clean_environment()
    
    print("🔧 Setting up clean environment...")
    
    # Kill any existing streamlit processes
    print("🔄 Checking for existing processes...")
    kill_existing_streamlit()
    
    # Find available port
    print("🔍 Finding available port...")
    try:
        port = find_available_port()
        print(f"✅ Port {port} is available")
    except RuntimeError as e:
        print(f"❌ {e}")
        print("💡 Try restarting your terminal")
        return
    
    # Streamlit command with clean flags
    cmd = [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--logger.level", "error",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false",
        "--server.fileWatcherType", "none",
        "--global.developmentMode", "false"
    ]
    
    print("=" * 50)
    print("🚀 Starting RAG Inventory Chatbot...")
    print(f"📱 App URL: http://localhost:{port}")
    print("⚙️  Press Ctrl+C to stop")
    print("=" * 50)
    
    try:
        # Suppress stdout for cleaner output
        with open(os.devnull, 'w') as devnull:
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE,
                universal_newlines=True
            )
            
            # Wait a moment for startup
            time.sleep(3)
            
            if process.poll() is None:
                print("✅ Chatbot started successfully!")
                print(f"🌐 Open: http://localhost:{port}")
                print("📝 Upload your CSV and start chatting!")
                print("\n💡 Tip: The app auto-loads with your API key")
                
                # Wait for process to complete
                process.wait()
            else:
                stdout, stderr = process.communicate()
                print("❌ Failed to start:")
                if stderr:
                    print(stderr)
                    
    except KeyboardInterrupt:
        print("\n🛑 Shutting down gracefully...")
        try:
            process.terminate()
            process.wait(timeout=5)
        except:
            process.kill()
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        print("✅ App stopped!")

if __name__ == "__main__":
    run_streamlit_app()