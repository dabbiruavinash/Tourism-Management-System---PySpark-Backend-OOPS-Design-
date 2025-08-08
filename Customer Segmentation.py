class CustomerSegmentation(BaseModule):
    
    def _initialize(self):
        self.segment_schema = StructType([
            StructField("tourist_id", StringType(), False),
            StructField("segment", StringType()),
            StructField("features", VectorUDT()),
            StructField("cluster_distance", FloatType()),
            StructField("last_updated", TimestampType())
        ])
        self.segments_df = self.spark.createDataFrame([], self.segment_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'segment':
            return self._perform_segmentation(params)
        elif action == 'get_segments':
            return self._get_segments(params)
        elif action == 'analyze_segments':
            return self._analyze_segments(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _perform_segmentation(self, params):
        # Get tourist features (would come from profile system in practice)
        feature_cols = params['feature_columns']
        tourist_data = params['tourist_data']
        
        # Assemble features
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features"
        )
        
        # Scale features
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features"
        )
        
        # Clustering algorithm
        k = params.get('num_clusters', 5)
        kmeans = KMeans(
            featuresCol="scaled_features",
            k=k,
            predictionCol="segment"
        )
        
        # Create pipeline
        pipeline = Pipeline(stages=[assembler, scaler, kmeans])
        model = pipeline.fit(tourist_data)
        
        # Apply clustering
        clustered = model.transform(tourist_data)
        
        # Calculate distance to centroid
        centers = model.stages[-1].clusterCenters()
        
        def calculate_distance(features, segment):
            center = centers[segment]
            return float(features.squared_distance(center))
        
        distance_udf = udf(calculate_distance, FloatType())
        clustered = clustered.withColumn(
            "cluster_distance",
            distance_udf(col("scaled_features"), col("segment"))
        )
        
        # Save segments
        segments = clustered.select(
            "tourist_id",
            col("segment").cast("string"),
            "features",
            "cluster_distance",
            lit(datetime.datetime.now()).alias("last_updated")
        )
        
        # Update existing segments
        existing_ids = [r.tourist_id for r in self.segments_df.select("tourist_id").distinct().collect()]
        new_segments = segments.filter(~col("tourist_id").isin(existing_ids))
        updated_segments = segments.filter(col("tourist_id").isin(existing_ids))
        
        # Remove old segments for updated tourists
        self.segments_df = self.segments_df.filter(~col("tourist_id").isin(existing_ids))
        
        # Add new segments
        self.segments_df = self.segments_df.union(new_segments).union(updated_segments)
        
        return {
            'model': model,
            'segments': segments,
            'cluster_centers': centers
        }
    
    def _get_segments(self, params):
        tourist_id = params.get('tourist_id')
        segment = params.get('segment')
        
        query = self.segments_df
        if tourist_id:
            query = query.filter(col("tourist_id") == tourist_id)
        if segment:
            query = query.filter(col("segment") == segment)
        
        return query.orderBy("cluster_distance")
    
    def _analyze_segments(self, params):
        analysis_type = params.get('type', 'profile')
        
        if analysis_type == 'profile':
            # Analyze characteristics of each segment
            return self.segments_df.groupBy("segment").agg(
                count("*").alias("count"),
                avg("cluster_distance").alias("avg_distance"),
                expr("percentile(cluster_distance, 0.5)").alias("median_distance")
            ).orderBy("count", ascending=False)
        
        elif analysis_type == 'feature_importance':
            # Calculate which features contribute most to segmentation
            # This would require access to the original feature columns
            feature_cols = params['feature_columns']
            
            # For each feature, calculate variance between clusters vs within clusters
            results = []
            for feature in feature_cols:
                # Calculate overall variance
                overall_var = self.segments_df.select(
                    variance(feature).alias("var")
                ).first().var
                
                # Calculate within-cluster variance
                within_var = self.segments_df.groupBy("segment").agg(
                    variance(feature).alias("cluster_var")
                ).agg(avg("cluster_var").alias("avg_within_var")).first().avg_within_var
                
                if overall_var == 0:
                    ratio = 0
                else:
                    ratio = 1 - (within_var / overall_var)
                
                results.append((feature, ratio))
            
            return self.spark.createDataFrame(results, ["feature", "separation_ratio"]) \
                .orderBy("separation_ratio", ascending=False)
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")