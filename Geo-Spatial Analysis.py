class GeoSpatialAnalysis(BaseModule):
    
    def _initialize(self):
        self.geo_schema = StructType([
            StructField("location_id", StringType(), False),
            StructField("name", StringType()),
            StructField("geo_type", StringType()),
            StructField("coordinates", ArrayType(ArrayType(DoubleType()))),
            StructField("properties", MapType(StringType(), StringType()))
        ])
        self.geo_df = self.spark.createDataFrame([], self.geo_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'add':
            return self._add_location(params)
        elif action == 'search':
            return self._search_locations(params)
        elif action == 'analyze':
            return self._analyze_spatial(params)
        elif action == 'route':
            return self._calculate_route(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _add_location(self, params):
        new_location = self.spark.createDataFrame([(
            params['location_id'],
            params.get('name'),
            params['geo_type'],
            params['coordinates'],
            params.get('properties', {})
        )], self.geo_schema)
        
        self.geo_df = self.geo_df.union(new_location)
        return True
    
    def _search_locations(self, params):
        query = self.geo_df
        
        if 'name' in params:
            query = query.filter(lower(col("name")).contains(lower(params['name'])))
        if 'geo_type' in params:
            query = query.filter(col("geo_type") == params['geo_type'])
        if 'properties' in params:
            for prop, value in params['properties'].items():
                query = query.filter(col(f"properties.{prop}") == value)
        
        return query
    
    def _analyze_spatial(self, params):
        analysis_type = params.get('type', 'density')
        
        if analysis_type == 'density':
            # Calculate point density in grid cells
            # This is simplified - would use proper geospatial functions in production
            min_lat = self.geo_df.select(expr("min(coordinates[0][0])")).first()[0]
            max_lat = self.geo_df.select(expr("max(coordinates[0][0])")).first()[0]
            min_lon = self.geo_df.select(expr("min(coordinates[0][1])")).first()[0]
            max_lon = self.geo_df.select(expr("max(coordinates[0][1])")).first()[0]
            
            grid_size = params.get('grid_size', 0.1)  # degrees
            
            # Create grid cells
            lat_steps = int((max_lat - min_lat) / grid_size) + 1
            lon_steps = int((max_lon - min_lon) / grid_size) + 1
            
            # Count points in each cell
            with_coords = self.geo_df.withColumn("lat", expr("coordinates[0][0]")) \
                                    .withColumn("lon", expr("coordinates[0][1]"))
            
            density = with_coords.withColumn(
                "lat_bin",
                ((col("lat") - min_lat) / grid_size).cast("integer")
            ).withColumn(
                "lon_bin",
                ((col("lon") - min_lon) / grid_size).cast("integer")
            ).groupBy("lat_bin", "lon_bin").agg(
                count("*").alias("point_count")
            )
            
            return density.orderBy("point_count", ascending=False)
        
        elif analysis_type == 'proximity':
            # Find locations near a reference point
            ref_lat = params['latitude']
            ref_lon = params['longitude']
            radius_km = params.get('radius_km', 10)
            
            distance_expr = """
                6371 * 2 * ASIN(SQRT(
                    POWER(SIN((RADIANS(coordinates[0][0]) - RADIANS({lat})) / 2), 2) +
                    COS(RADIANS({lat})) * COS(RADIANS(coordinates[0][0])) *
                    POWER(SIN((RADIANS(coordinates[0][1]) - RADIANS({lon})) / 2), 2)
                ))
            """.format(lat=ref_lat, lon=ref_lon)
            
            return self.geo_df.withColumn(
                "distance_km",
                expr(distance_expr)
            ).filter(col("distance_km") <= radius_km).orderBy("distance_km")
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
    
    def _calculate_route(self, params):
        # Simplified route calculation - would use proper routing algorithm in production
        points = params['points']  # List of (lat, lon) tuples
        if len(points) < 2:
            return []
        
        # Calculate distances between consecutive points
        route_segments = []
        total_distance = 0
        
        for i in range(len(points)-1):
            lat1, lon1 = points[i]
            lat2, lon2 = points[i+1]
            
            # Haversine distance
            dlat = math.radians(lat2 - lat1)
            dlon = math.radians(lon2 - lon1)
            a = (math.sin(dlat / 2) * math.sin(dlat / 2) +
                 math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
                 math.sin(dlon / 2) * math.sin(dlon / 2))
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
            distance = 6371 * c  # Earth radius in km
            
            total_distance += distance
            route_segments.append({
                'from': points[i],
                'to': points[i+1],
                'distance_km': distance,
                'cumulative_distance': total_distance
            })
        
        return {
            'route': route_segments,
            'total_distance': total_distance
        }
