import pytest

from carbonsched.db import guard_read_only


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "with x as (select 1) select * from x",
    "SELECT region, avg(value) FROM grid_hourly GROUP BY region;",
])
def test_allows_reads(sql):
    assert guard_read_only(sql)


@pytest.mark.parametrize("sql", [
    "DROP TABLE jobs",
    "SELECT 1; DROP TABLE jobs",
    "INSERT INTO approvals VALUES ('P-1','approved','agent',now(),'')",
    "SELECT * FROM url('http://example.com', 'CSV')",
    "SELECT * FROM file('/etc/passwd')",
    "ALTER TABLE jobs DELETE WHERE 1",
])
def test_blocks_writes_and_external_reads(sql):
    with pytest.raises(ValueError):
        guard_read_only(sql)
