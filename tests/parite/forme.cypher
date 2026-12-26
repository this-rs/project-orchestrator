// La forme d'une base Neo4j, une ligne par étiquette, par propriété et par lien : ce que `formes.py` compare.
// Une propriété dit combien de nœuds l'ont, et de quels types ; un texte vide est un type à part.
MATCH (n) WITH labels(n)[0] AS cle, count(n) AS combien
RETURN 'noeuds|' + cle + '|' + toString(combien) + '|' AS ligne
UNION
MATCH (n) UNWIND keys(n) AS k
WITH labels(n)[0] + ' ' + k AS cle, CASE WHEN toStringOrNull(n[k]) = '' THEN 'VIDE' ELSE replace(valueType(n[k]), ' NOT NULL', '') END AS type
WITH cle, type, count(*) AS combien ORDER BY type WITH cle, sum(combien) AS combien, collect(type) AS types
RETURN 'propriete|' + cle + '|' + toString(combien) + '|' + reduce(tous = '', t IN types | tous + CASE tous WHEN '' THEN '' ELSE ',' END + t) AS ligne
UNION
MATCH (a)-[r]->(b) WITH labels(a)[0] + ' ' + type(r) + ' ' + labels(b)[0] AS cle, count(*) AS combien
RETURN 'lien|' + cle + '|' + toString(combien) + '|' AS ligne
UNION
MATCH ()-[r]->() WITH type(r) AS cle, count(r) AS combien
RETURN 'liens|' + cle + '|' + toString(combien) + '|' AS ligne
UNION
MATCH ()-[r]->() UNWIND keys(r) AS k
WITH type(r) + ' ' + k AS cle, CASE WHEN toStringOrNull(r[k]) = '' THEN 'VIDE' ELSE replace(valueType(r[k]), ' NOT NULL', '') END AS type
WITH cle, type, count(*) AS combien ORDER BY type WITH cle, sum(combien) AS combien, collect(type) AS types
RETURN 'propriete-de-lien|' + cle + '|' + toString(combien) + '|' + reduce(tous = '', t IN types | tous + CASE tous WHEN '' THEN '' ELSE ',' END + t) AS ligne;
