import logging
from datetime import datetime
import json

class PerformanceLogger:
    """Log routing decisions and performance metrics"""
    
    def __init__(self, log_file: str = "router_performance.log"):
        self.log_file = log_file
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s'
        )
    
    def log_routing(self, query: str, model: str, metadata: dict):
        """Log a routing decision"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query_length": len(query),
            "model": model,
            "routing_layer": metadata.get("routing_layer"),
            "confidence": metadata.get("confidence"),
            "latency_ms": metadata.get("latency_ms"),
            "routing_time_ms": metadata.get("routing_time_ms"),
            "cache_hit": metadata.get("cache_hit")
        }
        logging.info(json.dumps(log_entry))