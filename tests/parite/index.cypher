// Des recherches exactes sur ce Neo4j, avant que PO le remplisse : il garde un index de ce nom quand il y en a un.
// Les siens arrondissent les nombres et ne comparent pas tout. La deuxième réponse leur échappe parfois, et tout ce
// qui part de ces recherches change avec elle.
DROP INDEX note_embeddings IF EXISTS;
DROP INDEX decision_embedding IF EXISTS;
DROP INDEX document_chunk_embeddings IF EXISTS;
DROP INDEX session_episode_embeddings IF EXISTS;
CREATE VECTOR INDEX note_embeddings FOR (n:Note) ON (n.embedding) OPTIONS {indexConfig: {
  `vector.dimensions`: 768, `vector.similarity_function`: 'cosine', `vector.quantization.enabled`: false,
  `vector.hnsw.m`: 512, `vector.hnsw.ef_construction`: 3200}};
CREATE VECTOR INDEX decision_embedding FOR (n:Decision) ON (n.embedding) OPTIONS {indexConfig: {
  `vector.dimensions`: 768, `vector.similarity_function`: 'cosine', `vector.quantization.enabled`: false,
  `vector.hnsw.m`: 512, `vector.hnsw.ef_construction`: 3200}};
CREATE VECTOR INDEX document_chunk_embeddings FOR (n:DocumentChunk) ON (n.embedding) OPTIONS {indexConfig: {
  `vector.dimensions`: 768, `vector.similarity_function`: 'cosine', `vector.quantization.enabled`: false,
  `vector.hnsw.m`: 512, `vector.hnsw.ef_construction`: 3200}};
CREATE VECTOR INDEX session_episode_embeddings FOR (n:SessionEpisode) ON (n.embedding) OPTIONS {indexConfig: {
  `vector.dimensions`: 768, `vector.similarity_function`: 'cosine', `vector.quantization.enabled`: false,
  `vector.hnsw.m`: 512, `vector.hnsw.ef_construction`: 3200}};
