from chat_trace_dashboard.application import run
from truststore import inject_into_ssl

inject_into_ssl()


if __name__ == "__main__":
    run()
