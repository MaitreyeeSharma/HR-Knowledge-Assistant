const assert=require('node:assert/strict')
const analyze=require('./analysis.js')
const sample=[
  {
    "query": "Leave carryover",
    "expected": "leave:4",
    "results": [
      "leave:2",
      "leave:4"
    ]
  },
  {
    "query": "Travel limits",
    "expected": "travel:3",
    "results": [
      "travel:3"
    ]
  },
  {
    "query": "Remote work",
    "expected": "remote:1",
    "results": []
  }
]
assert.ok(analyze(sample).flat().includes('MRR 0.500'))
assert.throws(()=>analyze([]))
assert.throws(()=>analyze([{}]))
assert.throws(()=>analyze(Array(501).fill(sample[0])))
assert.equal(analyze([sample[2]])[0][2],'Miss')
