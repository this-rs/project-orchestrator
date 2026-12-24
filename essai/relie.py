import neo4j, time
with neo4j.GraphDatabase.driver("bolt://127.0.0.1:7687", auth=("neo4j", "orchestrator123")) as d:
    with d.session() as s:
        s.run("RETURN 1").consume(); time.sleep(600)
