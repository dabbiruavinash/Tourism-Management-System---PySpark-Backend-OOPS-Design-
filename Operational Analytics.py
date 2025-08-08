class OperationalAnalytics(BaseModule):
    
    def _initialize(self):
        self.ops_schema = StructType([
            StructField("record_id", StringType(), False),
            StructField("operation_type", StringType()),
            StructField("timestamp", TimestampType()),
            StructField("resource_type", StringType()),
            StructField("resource_id", StringType()),
            StructField("metrics", MapType(StringType(), DoubleType())),
            StructField("status", StringType()),
            StructField("duration_seconds", DoubleType())
        ])
        self.ops_df = self.spark.createDataFrame([], self.ops_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'record':
            return self._record_operation(params)
        elif action == 'analyze':
            return self._analyze_operations(params)
        elif action == 'monitor':
            return self._monitor_operations(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _record_operation(self, params):
        new_op = self.spark.createDataFrame([(
            params['record_id'],
            params['operation_type'],
            params.get('timestamp', datetime.datetime.now()),
            params['resource_type'],
            params['resource_id'],
            params.get('metrics', {}),
            params.get('status', 'completed'),
            params.get('duration_seconds', 0.0)
        )], self.ops_schema)
        
        self.ops_df = self.ops_df.union(new_op)
        return True
    
    def _analyze_operations(self, params):
        analysis_type = params.get('type', 'efficiency')
        
        if analysis_type == 'efficiency':
            return self.ops_df.groupBy("operation_type", "resource_type").agg(
                count("*").alias("count"),
                avg("duration_seconds").alias("avg_duration"),
                stddev("duration_seconds").alias("stddev_duration"),
                expr("percentile(duration_seconds, 0.95)").alias("p95_duration")
            ).orderBy("avg_duration", ascending=False)
        
        elif analysis_type == 'resource_utilization':
            return self.ops_df.groupBy("resource_type", "resource_id").agg(
                count("*").alias("operation_count"),
                sum("duration_seconds").alias("total_utilization"),
                avg("metrics.cpu_usage").alias("avg_cpu"),
                avg("metrics.memory_usage").alias("avg_memory")
            ).orderBy("total_utilization", ascending=False)
        
        elif analysis_type == 'failure_analysis':
            return self.ops_df.filter(col("status") != "completed").groupBy(
                "operation_type",
                "status"
            ).agg(
                count("*").alias("failure_count"),
                avg("duration_seconds").alias("avg_duration")
            ).orderBy("failure_count", ascending=False)
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
    
    def _monitor_operations(self, params):
        window_size = params.get('window_size', '1 hour')
        
        # Calculate recent operation metrics
        recent_ops = self.ops_df.filter(
            col("timestamp") >= (datetime.datetime.now() - datetime.timedelta(hours=1))
        )
        
        summary = recent_ops.groupBy("operation_type").agg(
            count("*").alias("count"),
            avg("duration_seconds").alias("avg_duration"),
            sum(when(col("status") != "completed", 1).otherwise(0)).alias("failure_count")
        ).withColumn(
            "failure_rate",
            col("failure_count") / col("count")
        )
        
        # Identify anomalies (operations with unusually high duration or failure rate)
        overall_avg = recent_ops.agg(
            avg("duration_seconds").alias("avg_duration"),
            (sum(when(col("status") != "completed", 1).otherwise(0)) / count("*")).alias("avg_failure_rate")
        ).first()
        
        anomalies = summary.filter(
            (col("avg_duration") > 2 * overall_avg.avg_duration) |
            (col("failure_rate") > 2 * overall_avg.avg_failure_rate)
        )
        
        return {
            'summary': summary.orderBy("count", ascending=False),
            'anomalies': anomalies,
            'overall_metrics': overall_avg
        }
