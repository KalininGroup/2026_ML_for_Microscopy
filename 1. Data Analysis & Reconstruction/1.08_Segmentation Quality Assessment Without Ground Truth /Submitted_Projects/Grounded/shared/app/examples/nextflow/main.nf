// Makes masks, has them checked, and goes on with the accepted ones only. The rest waits for a person. See ../README.md

params.cases = "${projectDir}/cases"      // holds the folder images. The masks and the results are added to it
params.sample = "${projectDir}/sample"
params.models = 'model_1,model_2,model_3'

process SEGMENT {  // your own model goes here. This one takes the masks that come with the sample
    storeDir "${params.cases}/masks/${model}"  // where the check looks for them

    input:
    tuple val(name), path(image, stageAs: 'image/*'), val(model)

    output:
    path "${name}"

    script:
    """
    cp '${params.sample}/masks/${model}/${name}' .
    """
}

process CHECK {
    cache false  // a person may have decided since the last time. What is judged already is not judged again

    input:
    val masks  // only to wait for all of them

    output:
    path 'approved.csv'

    script:  // 3: done, and some images could not be judged. They wait for a person
    """
    grounded run '${params.cases}' --object lamella || [ \$? -eq 3 ]
    cp '${params.cases}/results/approved/approved.csv' .
    """
}

process MEASURE {
    input:
    tuple val(image), path(mask)

    output:
    path 'measured.csv'

    script:
    """
    uv run '${projectDir}/../measure.py' '${image}' '${mask}' > measured.csv
    """
}

workflow {
    images = channel.fromPath("${params.cases}/images/*.tif").map { image -> tuple(image.name, image) }
    SEGMENT(images.combine(channel.fromList(params.models.tokenize(','))))
    CHECK(SEGMENT.out.collect())
    accepted = CHECK.out
        .splitCsv(header: true)
        .map { row -> tuple(row['case'], file("${params.cases}/results/approved/${row.file}")) }
    MEASURE(accepted)
    MEASURE.out.collectFile(name: 'table.csv', storeDir: projectDir, seed: 'image,percent_lamella\n', sort: { part -> part.text })
}
