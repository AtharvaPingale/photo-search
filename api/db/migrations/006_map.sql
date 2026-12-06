-- the map view reads photos by rectangle; most libraries have many photos without GPS
CREATE INDEX photos_latlon_idx ON photos (lat, lon) WHERE lat IS NOT NULL;
