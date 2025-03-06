# right now just testing logging
import logging

logging.basicConfig(filename="test.log", level=logging.INFO)
print("Logging configured")

logging.info("Testing logging.info")
logging.warning("Testing logging.warning")
logging.error("Testing logging.error")
