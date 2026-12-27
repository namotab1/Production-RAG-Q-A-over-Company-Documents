# Platform Architecture Overview

## Infrastructure

Services run on Kubernetes in three regions: us-east, eu-west and ap-south.

## Data and Messaging

- PostgreSQL 15 is the primary data store.
- Kafka carries all domain events.
- Redis provides caching.

## Languages

Backend services are written in Go and Python.
