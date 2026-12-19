def roster(stage):
    first={'A':62026001,'B':62027001,'C':62028001}[stage]
    return {str(i)+'/'+p:4 if p=='cv' else 3 for i in range(first,first+10) for p in ['cv','minus','plus']}
