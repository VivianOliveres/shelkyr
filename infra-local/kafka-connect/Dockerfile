# Kafka Connect with the S3 sink installed at build time: a container start needs no
# network and cannot pick up a different connector version.
# The two versions are repeated in the image tag in ../docker-compose.yml.
FROM confluentinc/cp-kafka-connect:7.9.11

RUN confluent-hub install --no-prompt confluentinc/kafka-connect-s3:12.1.16
