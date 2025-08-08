class DestinationCatalog(BaseModule):
    
    def _initialize(self):
        self.destinations_schema = StructType([
            StructField("destination_id", StringType(), False),
            StructField("name", StringType()),
            StructField("location", StructType([
                StructField("latitude", DoubleType()),
                StructField("longitude", DoubleType())
            ])),
            StructField("category", StringType()),
            StructField("attributes", MapType(StringType(), StringType())),
            StructField("popularity_score", FloatType()),
            StructField("last_updated", TimestampType())
        ])
        self.destinations_df = self.spark.createDataFrame([], self.destinations_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'add':
            return self._add_destination(params)
        elif action == 'update':
            return self._update_destination(params)
        elif action == 'search':
            return self._search_destinations(params)
        elif action == 'geosearch':
            return self._geo_search(params)
        elif action == 'analyze':
            return self._analyze_destinations(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _add_destination(self, params):
        new_dest = self.spark.createDataFrame([(
            params['destination_id'],
            params.get('name'),
            {
                'latitude': params['location']['latitude'],
                'longitude': params['location']['longitude']
            },
            params.get('category'),
            params.get('attributes', {}),
            params.get('popularity_score', 0.0),
            datetime.datetime.now()
        )], self.destinations_schema)
        
        self.destinations_df = self.destinations_df.union(new_dest)
        return True
    
    def _update_destination(self, params):
        dest_id = params['destination_id']
        updates = params['updates']
        
        existing = self.destinations_df.filter(col("destination_id") == dest_id)
        if existing.count() == 0:
            return False
        
        updated = existing
        if 'name' in updates:
            updated = updated.withColumn("name", lit(updates['name']))
        if 'location' in updates:
            updated = updated.withColumn(
                "location",
                struct(
                    lit(updates['location']['latitude']).alias("latitude"),
                    lit(updates['location']['longitude']).alias("longitude")
                )
            )
        if 'category' in updates:
            updated = updated.withColumn("category", lit(updates['category']))
        if 'attributes' in updates:
            updated = updated.withColumn(
                "attributes",
                map_concat(col("attributes"), lit(updates['attributes']))
            )
        if 'popularity_score' in updates:
            updated = updated.withColumn("popularity_score", lit(updates['popularity_score']))
        
        updated = updated.withColumn("last_updated", lit(datetime.datetime.now()))
        self.destinations_df = self.destinations_df.filter(col("destination_id") != dest_id)
        self.destinations_df = self.destinations_df.union(updated)
        return True
    
    def _search_destinations(self, params):
        query = self.destinations_df
        
        if 'name' in params:
            query = query.filter(lower(col("name")).contains(lower(params['name'])))
        if 'category' in params:
            query = query.filter(col("category") == params['category'])
        if 'attributes' in params:
            for attr, value in params['attributes'].items():
                query = query.filter(col(f"attributes.{attr}") == value)
        if 'min_popularity' in params:
            query = query.filter(col("popularity_score") >= params['min_popularity'])
        
        return query.orderBy("popularity_score", ascending=False)
    
    def _geo_search(self, params):
        lat = params['latitude']
        lon = params['longitude']
        radius_km = params.get('radius_km', 50)
        
        # Haversine formula for distance calculation
        distance_expr = """
            6371 * 2 * ASIN(SQRT(
                POWER(SIN((RADIANS(location.latitude) - RADIANS({lat})) / 2), 2) +
                COS(RADIANS({lat})) * COS(RADIANS(location.latitude)) *
                POWER(SIN((RADIANS(location.longitude) - RADIANS({lon})) / 2), 2)
            ))
        """.format(lat=lat, lon=lon)
        
        return self.destinations_df.withColumn(
            "distance_km",
            expr(distance_expr)
        ).filter(col("distance_km") <= radius_km).orderBy("distance_km")
    
    def _analyze_destinations(self, params):
        analysis_type = params.get('type', 'popularity')
        
        if analysis_type == 'popularity':
            return self.destinations_df.groupBy("category").agg(
                avg("popularity_score").alias("avg_popularity"),
                count("*").alias("count")
            ).orderBy("avg_popularity", ascending=False)
        
        elif analysis_type == 'attribute_correlation':
            # Extract all attributes and analyze correlation with popularity
            exploded = self.destinations_df.select(
                "destination_id",
                "popularity_score",
                explode("attributes").alias("attr_key", "attr_value")
            )
            
            # Pivot attributes and calculate correlation
            pivoted = exploded.groupBy("destination_id", "popularity_score").pivot(
                "attr_key").agg(first("attr_value"))
            
            # Calculate correlation for each attribute
            numeric_cols = [c for c in pivoted.columns if c not in ['destination_id', 'popularity_score']]
            corr_results = []
            
            for col_name in numeric_cols:
                try:
                    corr = pivoted.select(
                        corr("popularity_score", col_name).alias("corr")
                    ).first()[0]
                    if corr is not None:
                        corr_results.append((col_name, corr))
                except:
                    continue
            
            return self.spark.createDataFrame(corr_results, ["attribute", "correlation"])
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")