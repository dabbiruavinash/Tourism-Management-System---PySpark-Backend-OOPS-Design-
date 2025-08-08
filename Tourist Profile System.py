class TouristProfileSystem(BaseModule):
    
    def _initialize(self):
        self.profile_schema = StructType([
            StructField("tourist_id", StringType(), False),
            StructField("demographics", MapType(StringType(), StringType())),
            StructField("preferences", ArrayType(StringType())),
            StructField("behavior_patterns", MapType(StringType(), FloatType())),
            StructField("last_updated", TimestampType())
        ])
        self.profiles_df = self.spark.createDataFrame([], self.profile_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'create':
            return self._create_profile(params)
        elif action == 'update':
            return self._update_profile(params)
        elif action == 'get':
            return self._get_profile(params)
        elif action == 'analyze':
            return self._analyze_profiles(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _create_profile(self, params):
        tourist_id = params['tourist_id']
        demographics = params.get('demographics', {})
        preferences = params.get('preferences', [])
        behavior = params.get('behavior_patterns', {})
        
        new_profile = self.spark.createDataFrame([(
            tourist_id,
            demographics,
            preferences,
            behavior,
            datetime.datetime.now()
        )], self.profile_schema)
        
        self.profiles_df = self.profiles_df.union(new_profile)
        return True
    
    def _update_profile(self, params):
        tourist_id = params['tourist_id']
        updates = params['updates']
        
        # Get existing profile
        existing = self.profiles_df.filter(col("tourist_id") == tourist_id)
        if existing.count() == 0:
            return False
        
        # Apply updates
        updated = existing
        if 'demographics' in updates:
            updated = updated.withColumn(
                "demographics",
                map_concat(col("demographics"), lit(updates['demographics']))
            )
        if 'preferences' in updates:
            updated = updated.withColumn(
                "preferences",
                array_union(col("preferences"), lit(updates['preferences']))
            )
        if 'behavior_patterns' in updates:
            updated = updated.withColumn(
                "behavior_patterns",
                map_concat(col("behavior_patterns"), lit(updates['behavior_patterns']))
            )
        
        # Update timestamp and replace
        updated = updated.withColumn("last_updated", lit(datetime.datetime.now()))
        self.profiles_df = self.profiles_df.filter(col("tourist_id") != tourist_id)
        self.profiles_df = self.profiles_df.union(updated)
        return True
    
    def _get_profile(self, params):
        tourist_id = params['tourist_id']
        profile = self.profiles_df.filter(col("tourist_id") == tourist_id).first()
        if not profile:
            return None
        return {
            'demographics': profile.demographics,
            'preferences': profile.preferences,
            'behavior_patterns': profile.behavior_patterns,
            'last_updated': profile.last_updated
        }
    
    def _analyze_profiles(self, params):
        analysis_type = params.get('type', 'segmentation')
        
        if analysis_type == 'segmentation':
            # Cluster tourists based on behavior patterns
            behavior_cols = params.get('behavior_columns', [
                'booking_frequency', 
                'avg_spend', 
                'preferred_season'
            ])
            
            # Extract behavior features
            feature_exprs = []
            for col_name in behavior_cols:
                feature_exprs.append(col(f"behavior_patterns.{col_name}"))
            
            assembler = VectorAssembler(
                inputCols=feature_exprs,
                outputCol="features"
            )
            
            # Handle nulls
            filled = self.profiles_df.na.fill(0, subset=[f"behavior_patterns.{c}" for c in behavior_cols])
            
            # Scale features
            scaler = StandardScaler(
                inputCol="features",
                outputCol="scaled_features"
            )
            
            # K-means clustering
            kmeans = KMeans(
                featuresCol="scaled_features",
                k=params.get('num_clusters', 5)
            )
            
            pipeline = Pipeline(stages=[assembler, scaler, kmeans])
            model = pipeline.fit(filled)
            
            # Add cluster assignments
            clustered = model.transform(filled)
            return clustered.select("tourist_id", "prediction")
        
        elif analysis_type == 'preference_analysis':
            # Analyze most common preferences
            exploded = self.profiles_df.select(
                "tourist_id",
                explode("preferences").alias("preference")
            )
            
            return exploded.groupBy("preference").count().orderBy("count", ascending=False)
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
