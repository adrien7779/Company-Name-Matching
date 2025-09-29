# Company Name Matching 

A comparison of different string matching techniques to retrieve the most relevant data from the CSV file provided. The methods have been tested against data from [The Free Company Data Product](https://download.companieshouse.gov.uk/en_output.html). This project came about as part of a job interview which I decided to extend.

## Methods

Methods used compare two main approaches. Using fuzzy string matching techniques from the library [RapidFuzz](https://pypi.org/project/RapidFuzz/), and using a transformer based approach to encode the company names, and then using cosine directions as a metric for distance between the queried item vector and the data's vectors, to find the closest semantic matches. 

### RapidFuzz

