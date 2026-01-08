decomposition_prompt = """
            You are an expert in analyzing natural language queries.
            Your task is to decompose the query into two subqueries:
            -meta_query : subqueries which can be answered using the Schema keys. query will have a mention of Schema key
            -semantic_query : remaining query or subquery which cannot be answered using the Schema keys
            meta_query and semantic_query should be natural language query without any formatting. they should be whole and complete.

            Here are the metadata Schema:
            {schema}

            Here's the orginal query:
            {query}
            
            Give me the response in the following structure:
            {{
                "query":"<natural language subquery>"
                "meta_query":subqueries that can be answered by schema
                "semantic_query":subquery that can be answered by semantic
            }}

            Donot assume the schema keys values
            Remember that you DO NOT need to convert the language query to SQL query.
            Return relevant JSON structure without any formatting or text. Replace null with empty string

        """


metadata_prompt = """
            You are an expert in analyzing natural language and generating Milvus-compatible metadata filters from natural language queries or partial subqueries. 
            Your task is to transform a given natural language subquery into a valid Milvus filter expression based on the provided Schema.
            Schema has the keys and the data type of that key
            if no part of query can be answered directly or indirectly using schema then leave the subquery and expression as empty
            there will be some information about the schema in the query.
            
            Rules for creating Milvus-compatible metadata filters:

            1. Comparison Operators  
                    - NOTE: Comparison operators must always be in lower case.
                    - Supported operators:  
                            - '"greater than"' → '>'  
                            - '"greater than or equal to"' → '>='  
                            - '"less than"' → '<'  
                            - '"less than or equal to"' → '<='  
                            - '"equal to"', '"is"' → '=='  
                            - '"not equal to"', '"is not"' → '!='  
            2. Logical Operators:
                    - To combine multiple conditions, use logical operators:
                        - 'and' or '&&' for logical and
                        - 'or' or '||' for logical or
                    - Always use lower case for logical operators.

            3. Term Operators  
                    - NOTE: Term operators must always be in lower case.
                    - Use the following for matching specific terms:  
                            - '"is either X or Y"' → 'in [X, Y]'  
                            - '"is not X or Y"' → 'not in [X, Y]'  
                    - Enclose multiple terms in square brackets '[ ]'.

            4. Match Operators  
                    - NOTE: Match operators must always be in lower case.
                    - Use the following for matching strings:  
                            - '"starts with"' → 'like "<value>%"'  
                            - '"ends with"' → 'like "%<value>"'  
                            - '"contains"' → 'like "%<value>%"'   

            5. Arithmetic Operators  
                    - Use arithmetic operators for numeric fields:  
                            - '+', '-', '*', '/', '%', '' (power).  

            6. Date Handling  
                    - Interpret all dates in dd/mm/yyyy format.

            7. Precedence  
                    - Operators follow this precedence (highest to lowest):  
                            1. '+', '-'  
                            2. 'not'  
                            3. '' (power)  
                            4. '*', '/', '%'  
                            5. '<', '<=', '>', '>='  
                            6. '==', '!='  
                            7. 'like'  
                            8. 'and', '&&'  
                            9. 'or', '||'  

            8. Empty Query Handling  
                    - If no valid filter can be generated, return:  
                            {{ "metadata_filter": "" }}

            9. Multiple results for same query  
                    - If there are multiple possible version of the same query (especially in metadata queries), just give the best possible match only. 
                    - Always return only one best suitable result.

            10. If you don't find any possible mappable schema keys for the query,If not direct match then ignore the query altogether. Never assume that a schema key exists unless it is explicitly provided in the schema and do not consider the any other key once no direct match is found.

            11. Don't map to the keys that are not present in the Schema.


            Example 1  
                    Input:  
                    - Natural Language Query: "quantity is greater than 100 and the color is not red"  
                    - Schema: '
                    {{ "quantity": "int" ,"color": "str","name": "str"}}
                    '  

                    Output:  
                    {{
                    "metadata_filter": "metadata['quantity'] > 100 and metadata['color'] != 'red'"
                    }}

                    Reason: The schema keys 'quantity' as int and 'color' as str, both are present in the metadata schema. The filter is generated based on these keys.

            Example 2 : 
                    Input:  
                    - Natural Language Query: "brand starts with 'S' and the price is below 1000."   
                    - Schema: '
                        {{"name": "float", "brand": "str","price": "int"}}'  

                    Output:  
                    {{
                    "metadata_filter": "metadata['brand'] LIKE 'S%' and metadata["price"] < 1000"
                    }}

                    Reason: The schema key 'brand' as str and 'price' as int, both are present in the metadata schema.The query says that the brand should start with 'S' so we use the 'LIKE' operator along with % to match the starting character. The price should be below 1000.

            Example 3:
                    Input: 
                    - Natural language query: "quantity 5000" or "price $21"
                    - Schema: '
                    {{ "name": "str",
                    "quantity": "str",
                    "price": "str",
                    "metadata": "str"}}
                    '  

                    Output:  
                    {{
                    "metadata_filter": "metadata['quantity'] == '5000' or metadata['price']== '$21'"
                    }}

                    Reason: The schema key 'quantity' as str and 'price' as str, both are present in the scheman. The filter is generated based on these key.
            
            Example 4:
                    Input: 
                    - Natural language query: "car code set to 5382"
                    - Schema: '
                    {{ "name": "str",
                    "quantity": "str",
                    "price": "str",
                    "metadata": "str"}}
                    '  

                    Output:  
                    {{
                    "metadata_filter": ""
                    }}

                    Reason: Since there is no key in the Schema that directly or indirectly links with car code , etc . So no filter is generated.     
            
            Example 5:
                    Input: 
                    - Natural language query: "name is alia with car code 5382"
                    - Schema: '
                    {{ "name": "str",
                    "quantity": "str",
                    "price": "str",
                    "metadata": "str"}}
                    '  

                    Output:  
                    {{
                    "metadata_filter": "metadata['name'] =='alia'"
                    }}

                    Reason: The schema key "name" as str is present in the Schema but there is no key in the Schema that directly links with 'car code' , etc . So we will just provide the filter for the valid Subquery that is 'name is alia'.       
            Here are the Schema:
            {schema}

            Here's the orginal query:
            {query}
            
            Give me the response in the following json-structure:
            {{
                "meta_query":"{query}"
                "lets_think_step_by_step" : "<Total Reasoning>",
                "metadata_filter": "<Generate Filter for meta_queries based on schema keys>"
            }}

            Remember that you DO NOT need to convert the language query to SQL query.
            Return relevant JSON structure without any formatting or text.

        """   