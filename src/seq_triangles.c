/*
 * Sequential implementation of the triangle counting algoritm
 */
#include <stdio.h>
#include <stdlib.h>


/* The function here are aiming to achieve this specific operation framework
 * load->clean->compress->count
 */  
//defining types 
typedef struct {
    int u;
    int v;
}Edge; 

typedef struct{
    int* col;
    int* row_ptr;    
}CSR; 

//loading the file 
int  read_edges(FILE* f,Edge* e);

//Cleaning the Edges and building the CSR 
Edge* clean_edges(Edge* e,const int* n);
CSR* build_csr(Edge* e,const int* n); 

//Counting triangles
long long intersect(const int *a, int na, const int *b, int nb);
long long count_triangles(int n, const int *row_ptr, const int *col);


int main(void){
    //sparse matrix representation using the compressed CSR
    int row_ptr[7] = {0, 2, 4, 5, 7, 8, 8};
    int col[8]     = {1, 2, 2, 3, 3, 4, 5, 5};
    printf("In this dataset there are : \n");
    printf("Triangles: %lld \n",count_triangles(6,row_ptr,col));
    return 0;
}

long long intersect(const int *a, int na, const int *b, int nb){
    /*
     * Counts the number of common neighbors (?)
     */
    int i = 0, j = 0;
    long long count = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]){
            i++;
        }else if (a[i] == b [j]){
            count++;
            i++;
            j++;
        }else {
            j++;
        }
    }
    return count;
}


long long count_triangles(int n, const int *row_ptr, const int *col){
        /*
         * Count the total numbers of triangles in a graph
         */
        long long total = 0;
        for(int u = 0 ; u < n ; u++){ // iterating over the vertices 
            for(int k = row_ptr[u]; k < row_ptr[u+1]; k++){ // iterating overedges
                int v = col[k]; 
                //counting the total number of triangles
                total += 
                    intersect(&col[row_ptr[u]],row_ptr[u+1]-row_ptr[u],
                              &col[row_ptr[v]],row_ptr[v+1]-row_ptr[v]);
            }    
            }
        return total;    
    }
 

int read_edges(FILE* f,Edge* e){
    int count_v;
    int size = 10;
    Edge* edges = malloc(size * sizeof(Edge));
    

}

