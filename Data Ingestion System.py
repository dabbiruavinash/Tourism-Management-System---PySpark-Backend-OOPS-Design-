class DataIngestionSystem(BaseModule):
    
    def _initialize(self):
        self.ingestion_strategies = {
            'csv': self._ingest_csv,
            'json': self._ingest_json,
            'parquet': self._ingest_parquet,
            'kafka': self._ingest_kafka,
            'jdbc': self._ingest_jdbc
        }
    
    def execute(self, params):
        source_type = params.get('source_type', 'csv')
        source_path = params['source_path']
        options = params.get('options', {})
        
        self._log_execution(f"Ingesting from {source_type} at {source_path}")
        
        if source_type not in self.ingestion_strategies:
            raise ValueError(f"Unsupported source type: {source_type}")
            
        return self.ingestion_strategies[source_type](source_path, options)
    
    def _ingest_csv(self, path, options):
        return self.spark.read.options(**options).csv(path)
    
    def _ingest_json(self, path, options):
        return self.spark.read.options(**options).json(path)
    
    def _ingest_parquet(self, path, options):
        return self.spark.read.options(**options).parquet(path)
    
    def _ingest_kafka(self, path, options):
        return self.spark.readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", path) \
            .options(**options) \
            .load()
    
    def _ingest_jdbc(self, path, options):
        return self.spark.read \
            .format("jdbc") \
            .option("url", path) \
            .options(**options) \
            .load()