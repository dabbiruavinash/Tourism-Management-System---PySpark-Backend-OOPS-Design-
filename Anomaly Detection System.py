class AnomalyDetectionSystem(BaseModule):
    
    def _initialize(self):
        self.methods = {
            'statistical': self._statistical_method,
            'clustering': self._clustering_method,
            'isolation_forest': self._isolation_forest,
            'autoencoder': self._autoencoder_method
        }
    
    def execute(self, params):
        df = params['dataframe']
        features = params['features']
        method = params.get('method', 'clustering')
        
        if method not in self.methods:
            raise ValueError(f"Unsupported anomaly detection method: {method}")
        
        self._log_execution(f"Detecting anomalies with {method} method")
        
        return self.methods[method](df, features)
    
    def _statistical_method(self, df, features):
        # Calculate z-scores for each feature
        results = []
        for feature in features:
            stats = df.select(
                mean(col(feature)).alias("mean"),
                stddev(col(feature)).alias("stddev")
            ).first()
            
            if not stats['stddev']:
                continue
                
            z_score = abs((col(feature) - stats['mean']) / stats['stddev'])
            anomalies = df.withColumn(f"{feature}_anomaly", z_score > 3)
            results.append(anomalies)
        
        # Combine results from all features
        if not results:
            return df.withColumn("is_anomaly", lit(False))
        
        combined = results[0]
        for i in range(1, len(results)):
            combined = combined.join(
                results[i].select("id", f"{features[i]}_anomaly"),
                "id"
            )
        
        # Mark as anomaly if any feature is anomalous
        anomaly_conditions = [col(f"{f}_anomaly") for f in features if f"{f}_anomaly" in combined.columns]
        if not anomaly_conditions:
            return df.withColumn("is_anomaly", lit(False))
        
        combined = combined.withColumn(
            "is_anomaly",
            reduce(lambda a, b: a | b, anomaly_conditions)
        )
        
        return combined
    
    def _clustering_method(self, df, features):
        # Use K-means to detect anomalies (points far from any cluster center)
        assembler = VectorAssembler(inputCols=features, outputCol="features")
        scaler = StandardScaler(inputCol="features", outputCol="scaled_features")
        kmeans = KMeans(featuresCol="scaled_features", k=3)
        
        pipeline = Pipeline(stages=[assembler, scaler, kmeans])
        model = pipeline.fit(df)
        
        # Calculate distance to nearest cluster center
        transformed = model.transform(df)
        
        def calculate_distance(features, centers, prediction):
            center = centers[prediction]
            return float(features.squared_distance(center))
        
        centers = model.stages[-1].clusterCenters()
        distance_udf = udf(
            lambda f, p: calculate_distance(f, centers, p),
            FloatType()
        )
        
        transformed = transformed.withColumn(
            "distance",
            distance_udf(col("scaled_features"), col("prediction"))
        )
        
        # Find outliers (top 5% farthest points)
        quantiles = transformed.approxQuantile("distance", [0.95], 0.05)
        threshold = quantiles[0]
        
        return transformed.withColumn(
            "is_anomaly",
            col("distance") > threshold
        )
    
    def _isolation_forest(self, df, features):
        # Note: Isolation Forest not natively in Spark ML, would need to use scikit-learn via pandas_udf
        raise NotImplementedError("Isolation Forest requires scikit-learn integration")
    
    def _autoencoder_method(self, df, features):
        # Note: Would require TensorFlowOnSpark setup
        raise NotImplementedError("Autoencoder implementation requires additional setup")
